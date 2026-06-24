import os
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.embeddings.base import Embeddings
from FlagEmbedding import BGEM3FlagModel
from typing import Optional

# ── 1. Minimal Embeddings Wrapper (query encoding only) ──────
# We only need this to encode the QUERY at search time
# Document vectors are already stored in index.faiss
class QueryEmbeddings(Embeddings):
    def __init__(self, model):
        self.model = model

    def embed_documents(self, texts):
        # Never called — documents already embedded in index.faiss
        return []

    def embed_query(self, text):
        # Only this is called — encodes your search query at runtime
        out = self.model.encode(
            [text],
            return_dense=False,
            return_sparse=False,
            return_colbert_vecs=True
        )
        return out['colbert_vecs'][0].mean(axis=0).tolist()

# ── 2. Load BGE-M3 for Query Encoding Only ───────────────────
# Much lighter than full pipeline — only used for query at search time
print('⏳ Loading BGE-M3 for query encoding ...')
model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
embeddings_obj = QueryEmbeddings(model)
print('✅ Model ready!')

# ── 3. Load FAISS Index ───────────────────────────────────────
FAISS_INDEX_PATH = 'faiss_colbert_index'
# Mac/Linux: FAISS_INDEX_PATH = '/home/yourname/embeddings/faiss_colbert_index'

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
# Pull texts directly from your already-loaded FAISS docstore
# No need to reload chunks — texts are already in index.pkl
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
# 0.4 BM25 + 0.6 FAISS — semantic slightly favored for financial docs
ensemble_retriever = EnsembleRetriever(
    retrievers = [bm25_retriever, faiss_retriever],
    weights    = [0.4, 0.6]
)
print('✅ Ensemble retriever ready!')

# ── 7. Test Query ─────────────────────────────────────────────
query   = "What are the traditional fermentation techniques used in the production of Korean Kimchi?"
results = ensemble_retriever.invoke(query)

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