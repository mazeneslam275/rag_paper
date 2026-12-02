# 📚 Research Paper Retrieval-Augmented Generation (RAG) System

A modular, citation-enabled **Retrieval-Augmented Generation (RAG)** pipeline built to ingest, index, and query academic research papers using **Hybrid Search** (Dense Vector Search + Sparse Lexical Search) and **Reciprocal Rank Fusion (RRF)**.

---

## 🏗️ Project Architecture

```text
ml-project-main/
├── data/
│   └── processed/
│       ├── chroma_db/            # Persistent ChromaDB vector store
│       └── chunks.json           # Processed text chunks with page/source metadata
├── paper/                        # Raw academic PDF documents (arXiv papers)
│   ├── 2002.08909v1.pdf
│   ├── 2005.11401v4.pdf          # Lewis et al. (2020) - RAG
│   ├── 2106.09685v2.pdf
│   ├── 2201.11903v6.pdf
│   ├── 2307.03172v3.pdf
│   └── 2310.11511v1.pdf
├── src/
│   ├── ingestion/
│   │   ├── loader.py             # PDF parsing (PyMuPDF) & overlapping chunking
│   │   ├── embedder.py           # Dense embeddings via Sentence-Transformers
│   │   └── indexer.py            # ChromaDB indexing & JSON serialization
│   ├── retrieval/
│   │   ├── hybrid_retriever.py   # Combines ChromaDB semantic search & BM25
│   │   └── reciprocal_rank_fusion.py # RRF re-ranking algorithm
│   ├── scripts/
│   │   ├── run_ingestion.py      # End-to-end document ingestion pipeline
│   │   └── test_hybrid_search.py # CLI verification for hybrid retrieval
│   ├── __init__.py
│   └── config.py                 # Centralized paths, chunking, and model settings
├── .env                          # Environment variables (GROQ_API_KEY)
├── .gitignore
├── pyproject.toml
├── requirement.txt
└── README.md
```

---

## 🚀 Key Features

* **Metadata-Preserving Ingestion:** Extracts text from PDFs using `PyMuPDF` while retaining source filenames and exact page numbers for accurate citations.
* **Hybrid Retrieval Engine:**
  * **Dense Search:** Semantic similarity using `all-MiniLM-L6-v2` embeddings stored in a persistent **ChromaDB** collection.
  * **Sparse Search:** Keyword-based lexical matching using **BM25 (`rank-bm25`)**.
* **Reciprocal Rank Fusion (RRF):** Merges and re-ranks results from both dense and sparse retrievers to maximize retrieval recall and precision.
* **Modular & Configurable:** All model parameters, chunk sizes, and directory paths are managed centrally via `src/config.py`.

---

## 🛠️ Tech Stack

* **PDF Parsing:** PyMuPDF (`fitz`)
* **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
* **Vector Database:** ChromaDB (`PersistentClient`)
* **Lexical Search:** `rank-bm25`
* **LLM Inference:** Groq API (`llama-3.3-70b-versatile`)
* **Data & UI:** Pandas, NumPy, Streamlit

---

## ⚙️ Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/mazeneslam275/rag_paper.git](https://github.com/mazeneslam275/rag_paper.git)
   cd rag_paper
   ```

2. **Install dependencies:**
   ```bash
   python -m pip install -r requirement.txt
   ```

3. **Configure environment variables:**
   Create a `.env` file in the root directory and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

---

## ▶️ Usage

### 1. Run Document Ingestion
Parse all PDFs in `paper/`, generate embeddings, and populate ChromaDB:
```bash
python -m src.scripts.run_ingestion
```

### 2. Test Hybrid Retrieval
Verify semantic + keyword retrieval and inspect source/page citations:
```bash
python -m src.scripts.test_hybrid_search
```

---

## 🗺️ Roadmap

- [x] **Stage 1:** Document parsing & metadata-aware chunking (`loader.py`)
- [x] **Stage 2:** Vector indexing with ChromaDB & Hybrid Search with RRF (`indexer.py`, `hybrid_retriever.py`)
- [ ] **Stage 3:** Grounded answer generation & strict citation formatting (`src/generation/`)
- [ ] **Stage 4:** Automated evaluation suite (`Recall@k`, citation accuracy, abstention testing)
- [ ] **Stage 5:** Interactive Streamlit web interface (`app.py`)
