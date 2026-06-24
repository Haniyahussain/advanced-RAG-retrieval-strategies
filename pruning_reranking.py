import os
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.embeddings.base import Embeddings
from FlagEmbedding import BGEM3FlagModel, FlagReranker
from typing import Optional

# ── 1. Embeddings Wrapper (query encoding only) ───────────────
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

# ── 2. Load BGE-M3 for Query Encoding ────────────────────────
print('⏳ Loading BGE-M3 for query encoding ...')
model          = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
embeddings_obj = QueryEmbeddings(model)
print('✅ BGE-M3 ready!')

# ── 3. Load BGE Reranker v2-m3 ───────────────────────────────
# use_fp16=False because we are on CPU (fp16 is for GPU only)
print('⏳ Loading BAAI/bge-reranker-v2-m3 ...')
reranker = FlagReranker(
    'BAAI/bge-reranker-v2-m3',
    use_fp16=False    # ← False for CPU, True if you have GPU
)
print('✅ Reranker ready!')

# ── 4. Load FAISS Index ───────────────────────────────────────
FAISS_INDEX_PATH = 'faiss_colbert_index'

print('⏳ Loading FAISS index ...')
vectorstore = FAISS.load_local(
    FAISS_INDEX_PATH,
    embeddings_obj,
    allow_dangerous_deserialization=True
)
print(f'✅ FAISS index loaded!')
print(f'   Vectors : {vectorstore.index.ntotal}')
print(f'   Dim     : {vectorstore.index.d}')

# ── 5. FAISS Retriever (Semantic Search) ─────────────────────
faiss_retriever = vectorstore.as_retriever(
    search_type   = 'similarity',
    search_kwargs = {'k': 5}
)

# ── 6. BM25 Retriever (Keyword Search) ───────────────────────
docs_list = [
    vectorstore.docstore.search(doc_id)
    for doc_id in vectorstore.index_to_docstore_id.values()
]
print(f'✅ Extracted {len(docs_list)} docs from FAISS docstore for BM25')

bm25_retriever = BM25Retriever.from_documents(
    docs_list,
    k = 5
)

# ── 7. Ensemble Retriever ─────────────────────────────────────
ensemble_retriever = EnsembleRetriever(
    retrievers = [bm25_retriever, faiss_retriever],
    weights    = [0.4, 0.6]
)
print('✅ Ensemble retriever ready!')

# ── 8. Reranking Config ───────────────────────────────────────
SCORE_THRESHOLD = 0.50   # drop chunks below this FAISS similarity score
RERANK_TOP_N    = 3      # final chunks to pass to LLM after reranking

# ── 9. Prune + Rerank Function ────────────────────────────────
def prune_and_rerank(query: str, results: list) -> list:
    """
    Two-stage pipeline:
    Stage 1 — FAISS score threshold  : drops obvious noise chunks instantly
    Stage 2 — BGE reranker-v2-m3     : precise (query, chunk) relevance scoring
    """

    # ── Build FAISS score lookup ──────────────────────────────
    faiss_scores = {
        doc.page_content[:200]: round(1 / (1 + score), 4)
        for doc, score in vectorstore.similarity_search_with_score(query, k=20)
    }

    print(f'\n{"─"*60}')
    print(f'  Reranking pipeline — {len(results)} chunks in')
    print(f'{"─"*60}')

    # ── Stage 1: FAISS Score Threshold ───────────────────────
    stage1_kept    = []
    stage1_dropped = []

    for doc in results:
        score = faiss_scores.get(doc.page_content[:200], None)
        if score is None:
            # BM25-only chunk — no FAISS score, keep by default
            stage1_kept.append((doc, score))
        elif score >= SCORE_THRESHOLD:
            stage1_kept.append((doc, score))
        else:
            stage1_dropped.append((doc, score))

    print(f'\n  Stage 1 — FAISS score threshold (cutoff: {SCORE_THRESHOLD})')
    print(f'  Kept    : {len(stage1_kept)} chunks')
    print(f'  Dropped : {len(stage1_dropped)} chunks')
    for doc, score in stage1_dropped:
        preview = doc.page_content[:60].replace('\n', ' ')
        print(f'    ✗ score {score} — "{preview}..."')

    if not stage1_kept:
        print('  ⚠ All chunks dropped by threshold — returning raw results')
        return results

    # ── Stage 2: BGE Reranker v2-m3 ──────────────────────────
    # FlagReranker takes list of [query, passage] pairs
    # Returns raw logit scores — higher = more relevant
    # No fixed range (unlike cosine similarity)
    pairs     = [[query, doc.page_content] for doc, _ in stage1_kept]
    ce_scores = reranker.compute_score(pairs)
    # normalize=True converts raw logits → (0, 1) range
    # makes scores easier to interpret and compare

    # Handle single result edge case — compute_score returns float not list
    if isinstance(ce_scores, float):
        ce_scores = [ce_scores]

    # Attach reranker score to each doc
    scored = [
        (doc, faiss_score, float(ce_score))
        for (doc, faiss_score), ce_score in zip(stage1_kept, ce_scores)
    ]

    # Sort by reranker score descending
    scored.sort(key=lambda x: x[2], reverse=True)

    # ── Print detailed reranking breakdown ───────────────────
    print(f'\n  Stage 2 — BGE reranker-v2-m3 (keeping top {RERANK_TOP_N})')
    print(f'  {"Rank":<6} {"BGE Score":<12} {"FAISS":<12} {"ChunkID":<10} Preview')
    print(f'  {"─"*4:<6} {"─"*9:<12} {"─"*5:<12} {"─"*7:<10} {"─"*30}')
    for rank, (doc, faiss_score, bge_score) in enumerate(scored, start=1):
        cid         = doc.metadata.get('chunk_id', '?')
        preview     = doc.page_content[:40].replace('\n', ' ')
        kept_label  = '<-- kept' if rank <= RERANK_TOP_N else ''
        faiss_label = str(faiss_score) if faiss_score else 'BM25-only'
        print(f'  {rank:<6} {bge_score:<12.4f} {faiss_label:<12} {str(cid):<10} "{preview}..." {kept_label}')

    print(f'{"─"*60}\n')

    return [doc for doc, _, _ in scored[:RERANK_TOP_N]]


# ── 10. Interactive Query Loop ────────────────────────────────
# Load once — query as many times as you want
print('\n✅ Full pipeline ready!')
print('   BGE-M3 → Ensemble (FAISS + BM25) → BGE Reranker v2-m3')

while True:
    query = input('\n🔍 Enter query (or "exit" to quit): ').strip()
    if query.lower() == 'exit':
        break
    if not query:
        continue

    # Stage 1 — Ensemble retrieval
    raw_results = ensemble_retriever.invoke(query)

    # Stage 2 — Prune + rerank
    final_results = prune_and_rerank(query, raw_results)

    print(f'\n📄 Top {len(final_results)} final results:\n')
    for i, doc in enumerate(final_results):
        print(f'[{i+1}] {doc.page_content}')
        print(f'     Metadata : {doc.metadata}')
        print('---')