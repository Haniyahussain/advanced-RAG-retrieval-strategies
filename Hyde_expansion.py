import os
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.embeddings.base import Embeddings
from FlagEmbedding import BGEM3FlagModel
from typing import Optional
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv() 
 
GOOGLE_API_KEY = os.environ.get('GOOGLE_API_KEY', '')
if not GOOGLE_API_KEY:
    raise ValueError(
        'GOOGLE_API_KEY is not set.\n'
        'Windows : set GOOGLE_API_KEY=your-key-here  (in terminal before running)\n'
        'Mac/Linux: export GOOGLE_API_KEY=your-key-here'
    )
 
gemini_client = genai.Client(api_key=GOOGLE_API_KEY)
GEMINI_MODEL  = 'gemini-3-flash-preview'   # swap to 'gemini-2.5-flash-preview-05-20' when available
print('✅ Gemini ready!')
 
# ── 1. Minimal Embeddings Wrapper (query encoding only) ──────
class QueryEmbeddings(Embeddings):
    def __init__(self, model):
        self.model = model
 
    def embed_documents(self, texts):
        return []
 
    def embed_query(self, text):
        out = self.model.encode(
            [text],
            return_dense=False,
            return_sparse=False,
            return_colbert_vecs=True
        )
        return out['colbert_vecs'][0].mean(axis=0).tolist()
 
# ── 2. Load BGE-M3 for Query Encoding Only ───────────────────
print('⏳ Loading BGE-M3 for query encoding ...')
model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
embeddings_obj = QueryEmbeddings(model)
print('✅ Model ready!')
 
# ── 3. Load FAISS Index ───────────────────────────────────────
FAISS_INDEX_PATH = 'faiss_colbert_index'
 
print(f'⏳ Loading FAISS index ...')
vectorstore = FAISS.load_local(
    FAISS_INDEX_PATH,
    embeddings_obj,
    allow_dangerous_deserialization=True
)
print(f'✅ FAISS index loaded!')
print(f'   Vectors : {vectorstore.index.ntotal}')
print(f'   Dim     : {vectorstore.index.d}')
 
# ── 4. FAISS Retriever (Semantic Search) ─────────────────────
faiss_retriever = vectorstore.as_retriever(
    search_type   = 'similarity',
    search_kwargs = {'k': 5}
)
 
# ── 5. BM25 Retriever (Keyword Search) ───────────────────────
# from_documents preserves chunk_id metadata
docs_list = [
    vectorstore.docstore.search(doc_id)
    for doc_id in vectorstore.index_to_docstore_id.values()
]
print(f'✅ Extracted {len(docs_list)} docs from FAISS docstore for BM25')
 
bm25_retriever = BM25Retriever.from_documents(
    docs_list,
    k = 5
)
 
# ── 6. Ensemble Retriever ─────────────────────────────────────
# weights = [BM25, FAISS] — must sum to 1.0
# 0.4 BM25 + 0.6 FAISS — semantic slightly favored
ensemble_retriever = EnsembleRetriever(
    retrievers = [bm25_retriever, faiss_retriever],
    weights    = [0.4, 0.6]
)
print('✅ Ensemble retriever ready!')
 
# ── HyDE: Hypothetical Document Embedding ────────────────────
# HOW IT WORKS:
#   1. User query comes in
#   2. Gemini generates a short hypothetical answer (as a document excerpt)
#   3. That hypothetical text is embedded with BGE-M3 and used to search FAISS
#   4. BM25 still runs on the original query — HyDE only improves FAISS leg
#
# WHY IT HELPS:
#   Short questions and dense document chunks live far apart in vector space.
#   A fake answer looks much more like a real answer, so FAISS finds closer matches.
 
def generate_hypothetical_answer(query: str) -> str:
    """
    Uses Gemini to generate a short hypothetical document passage
    that would answer the query. This is embedded instead of the raw query.
    Falls back to the original query if generation fails.
    """
    prompt = (
        f"Write a short, factual passage (2-4 sentences) that directly answers "
        f"the following question. Write it as if it were an excerpt from a document, "
        f"not as a conversational reply. Do not say 'according to' or reference any source.\n\n"
        f"Question: {query}"
    )
 
    try:
        response = gemini_client.models.generate_content(
            model    = GEMINI_MODEL,
            contents = prompt,
            config   = types.GenerateContentConfig(max_output_tokens=1024)
        )
        hypothetical = response.text.strip()
        return hypothetical
 
    except Exception as e:
        print(f'⚠ HyDE generation failed ({e}) — falling back to raw query')
        return query
 
 
def retrieve_with_hyde(query: str):
    """
    HyDE-aware retrieval:
      - FAISS searches using the embedded hypothetical answer
      - BM25 searches using the original query
    Results are deduplicated by chunk_id and returned.
    """
    # Step 1 — generate hypothetical answer with Gemini
    hypothetical = generate_hypothetical_answer(query)
    print(f'\n💭 HyDE hypothetical answer:\n   {hypothetical}\n')
 
    # Step 2 — embed hypothetical and search FAISS
    hyde_faiss_results = vectorstore.similarity_search(hypothetical, k=5)
 
    # Step 3 — BM25 on original query (unchanged)
    bm25_results = bm25_retriever.invoke(query)
 
    # Step 4 — deduplicate by chunk_id, preserve order (FAISS first)
    seen     = set()
    combined = []
    for doc in hyde_faiss_results + bm25_results:
        cid = doc.metadata.get('chunk_id', doc.page_content[:80])
        if cid not in seen:
            seen.add(cid)
            combined.append(doc)
 
    return combined
 
 
# ── 7. Test Query ─────────────────────────────────────────────
query   = "What are the three scaling laws governing AI according to the text?"
results = retrieve_with_hyde(query)
 
faiss_scores = {
    doc.page_content[:200]: round(1 / (1 + score), 4)
    for doc, score in vectorstore.similarity_search_with_score(query, k=10)
}
 
print(f'\n🔍 Query: {query}')
print(f'📄 Top {len(results)} results:\n')
for i, doc in enumerate(results):
    print(f'[{i+1}] {doc.page_content}')
    print(f'     Metadata: {doc.metadata}')
    score = faiss_scores.get(doc.page_content[:200], 'N/A (BM25-only)')
    print(f'     Similarity Score: {score}')
    print('---')