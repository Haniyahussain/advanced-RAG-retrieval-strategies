# Advanced RAG Retrieval Lab: FAISS Architectures & Search Strategies

A professional developer reference and sandbox showcasing advanced retrieval architectures and optimization strategies for Retrieval-Augmented Generation (RAG) pipelines. This repository implements standalone modular search patterns and orchestrates them into a stateful workflow using **LangGraph**, **FAISS**, **BM25**, and **BGE-M3**.

## 🎯 Project Purpose

In production RAG systems, retrieving the wrong context blocks or losing layout continuity degrades LLM precision. This repository acts as a blueprint to benchmark vector topologies—comparing **Dense Embeddings** against **ColBERT Multi-Vector Mean-Pooling**—and implements advanced multi-stage query optimization pipelines to maximize retrieval precision.

---

## 🏗️ Core Vector Architectures (Built with BGE-M3)

This codebase handles evaluation tracks across two distinct vector parsing methodologies leveraging the multi-functional **BAAI/bge-m3** model:

### 1. FAISS Dense Index (`retrievers_dense.py`)
* **Mechanism:** Documents are mapped to a traditional static 1024-dimensional dense vector space.
* **Use Case:** Optimized for high-level semantic matching, rapid global context lookups, and baseline similarity metrics where low latency is critical.

### 2. FAISS ColBERT Index (`retrievers.py`)
* **Mechanism:** Retains contextual token-sequence vectors (`colbert_vecs`) from the late-interaction framework. The custom query embeddings layer performs runtime pooling via a tensor average calculation (`mean(axis=0)`).
* **Use Case:** Captures deep token-level semantic alignments—ideal for granular financial reporting and precise cross-column lookups.

---

## 🗺️ Implemented Retrieval Strategies

This sandbox includes individual script modules to test four advanced pipeline design patterns:

### 🧬 1. Hybrid Ensemble Search
* **Files:** `retrievers.py`, `retrievers_dense.py`
* **Strategy:** Blends sparse keyword matching (**BM25**) with semantic vector search (**FAISS**) using a weighted coefficient model (`0.4 BM25 + 0.6 FAISS`). This catches precise product numbers or IDs without losing abstract topical concepts.

### 🧠 2. Hypothetical Document Embeddings (HyDE)
* **File:** `Hyde_expansion.py`
* **Strategy:** Translates raw user queries into a "hypothetical answer" using an LLM (Gemini 3 Flash). The index is then queried using this synthesized answer, removing query-to-document vocabulary asymmetry.

### ↔️ 3. Adjacent Chunk Expansion (Windowing)
* **File:** `chunk_expansion.py`
* **Strategy:** Resolves granular splits by fetching a single high-similarity text segment, then references a tracking dictionary (`id_to_doc`) to pull surrounding elements (`chunk_id - 1` and `chunk_id + 1`). This allows small embedding inputs to deliver comprehensive context windows to the LLM.

### 🎯 4. Cross-Encoder Pruning & Reranking
* **File:** `pruning_reranking.py`
* **Strategy:** Widens the initial retrieval funnel ($K=10$), then sweeps candidates through a state-of-the-art Cross-Encoder model (`BAAI/bge-reranker-v2-m3`) to calculate true prompt-to-context relevance scores, dropping poor candidates to optimize the token budget.

