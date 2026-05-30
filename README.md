# 📄 RAG-Based Document Q&A System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-Ollama-green?style=for-the-badge)
![Vector DB](https://img.shields.io/badge/Vector_DB-FAISS-orange?style=for-the-badge)
![UI](https://img.shields.io/badge/UI-Streamlit-red?style=for-the-badge&logo=streamlit)
![Embeddings](https://img.shields.io/badge/Embeddings-SentenceTransformers-purple?style=for-the-badge)

**Ask questions. Get intelligent answers. From YOUR documents — privately, locally.**

[Features](#-features) • [Architecture](#-architecture) • [How It Works](#-how-it-works) • [Installation](#-installation--setup) • [Usage](#-usage) • [Project Structure](#-project-structure)

</div>

---

## 🎯 What is This?

A fully local, **end-to-end Retrieval-Augmented Generation (RAG) pipeline** that allows users to upload any PDF or TXT document and ask natural language questions — receiving accurate, context-grounded answers powered by a local Large Language Model.

**No API keys. No cloud. No data leaves your machine.**

This project demonstrates a production-grade RAG architecture built from scratch, covering the complete data lifecycle:

```
Raw Documents → Extraction → Chunking → Embedding → Vector Indexing → Semantic Search → LLM Answer
```

---

## ✨ Features

- 📂 **Multi-format support** — Upload PDF or TXT documents
- ⚡ **Smart caching** — FAISS index saved on first run; instantly reloaded on revisit (no re-processing!)
- 🔍 **Semantic search** — Finds the most relevant chunks using cosine similarity, not just keywords
- 🤖 **Local LLM inference** — Powered by Ollama; runs completely offline
- 🧹 **Data cleaning pipeline** — Handles malformed encoding, empty records, and edge cases
- 🏗️ **Modular architecture** — Swap vector store (FAISS → PostgreSQL) or LLM backend with minimal code changes
- 🖥️ **Interactive UI** — Clean Streamlit interface for document upload and Q&A

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        INGESTION PIPELINE                    │
│                                                             │
│  PDF/TXT File                                               │
│      │                                                      │
│      ▼                                                      │
│  DocumentLoader ──► TextChunker ──► EmbeddingModel          │
│  (read_document)    (chunking)      (SentenceTransformer)   │
│                                           │                 │
│                                           ▼                 │
│                                    FAISS Index              │
│                                    (saved to disk)          │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                         QUERY PIPELINE                       │
│                                                             │
│  User Question                                              │
│      │                                                      │
│      ▼                                                      │
│  Embed Query ──► Semantic Search ──► Top-K Chunks           │
│                  (FAISS index)            │                 │
│                                           ▼                 │
│                                    Ollama LLM               │
│                                    (answer_with_llm)        │
│                                           │                 │
│                                           ▼                 │
│                                    Final Answer ✅          │
└─────────────────────────────────────────────────────────────┘
```

---

## ⚙️ How It Works

### Step 1 — Document Ingestion
When a file is uploaded, a unique **hash** is computed from its bytes. This hash is used to:
- Name the saved file in `data/uploads/`
- Create a dedicated index folder in `index/`
- Enable **instant cache lookup** — if the index exists, skip re-processing entirely

### Step 2 — Text Processing Pipeline
```python
text = read_document(upload_path)   # Extract raw text from PDF/TXT
chunks = chunking(text)             # Split into clean, overlapping chunks
index, model = build_faiss_index(chunks)  # Embed + index into FAISS
```

### Step 3 — Vector Indexing
Each text chunk is converted into a **dense vector embedding** using `all-MiniLM-L6-v2` (a lightweight, high-performance sentence transformer). Embeddings are stored in a **FAISS index** for millisecond-speed similarity search.

### Step 4 — Semantic Search + LLM Answer
```python
results = semantic_search(query, chunks, index, model)  # Find top-K relevant chunks
answer = answer_with_llm(results, query)                # Feed to LLM for final answer
```

The local Ollama LLM receives the retrieved context + user question and generates a grounded, accurate answer — no hallucinations from missing context!

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|---|---|---|
| **Language** | Python 3.10+ | Core development |
| **UI** | Streamlit | Interactive web interface |
| **Embeddings** | sentence-transformers (`all-MiniLM-L6-v2`) | Text → Vector conversion |
| **Vector Store** | FAISS | Fast similarity search |
| **LLM** | Ollama (local) | Answer generation |
| **PDF Parsing** | PyPDF / pdfplumber | Document extraction |
| **Caching** | pickle + file hash | Index persistence |

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.ai) installed and running locally

### 1. Clone the repository
```bash
git clone https://github.com/FarhanUllah382/RAG-based-Q-A-System.git
cd RAG-based-Q-A-System
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Pull an Ollama model
```bash
ollama pull llama3   # or mistral, phi3, gemma, etc.
ollama serve         # Start the local LLM server
```

### 4. Run the app
```bash
streamlit run app.py
```

### 5. Open in browser
```
http://localhost:8501
```

---

## 💻 Usage

1. **Upload** a PDF or TXT document using the file uploader
2. **Wait** for the index to build (first time only — subsequent runs load instantly ⚡)
3. **Type** your question in the text input
4. **Get** a context-grounded answer from the local LLM

---

## 📁 Project Structure

```
RAG-based-Q-A-System/
│
├── app.py                    # Main Streamlit application & pipeline orchestration
│
├── backend/
│   ├── document_loader.py    # PDF/TXT extraction & text cleaning
│   ├── chunking.py           # Text splitting with overlap for context preservation
│   ├── embeddings.py         # Sentence embedding + FAISS index builder
│   └── rag.py                # Semantic search + Ollama LLM answer generation
│
├── utils/
│   └── file_hash.py          # SHA-based file hashing for smart cache lookup
│
├── data/
│   └── uploads/              # Uploaded document storage
│
├── index/                    # Persisted FAISS indexes (per document)
│
└── requirements.txt          # Project dependencies
```

---

## 🔑 Key Engineering Decisions

| Decision | Reasoning |
|---|---|
| **File hashing for cache** | Avoids expensive re-embedding on repeated uploads |
| **Modular backend** | Each component (loader, chunker, embedder, LLM) is independently swappable |
| **Local LLM (Ollama)** | Full data privacy — no external API calls |
| **FAISS over simple search** | Scales to large documents; millisecond retrieval |
| **Streamlit UI** | Rapid prototyping with clean UX for non-technical users |

---

## 🔮 Future Improvements

- [ ] Support for multi-document querying
- [ ] Conversation history / multi-turn Q&A
- [ ] Swap FAISS for ChromaDB or Pinecone for cloud deployment
- [ ] Add confidence scores and source citations per answer
- [ ] Support DOCX, HTML, and Markdown formats
- [ ] Docker containerization for one-command deployment

---

## 👨‍💻 Author

**Farhan Ullah**
BS Software Engineering — GIKI (Ghulam Ishaq Khan Institute)
Specialization: AI, Generative AI & Agentic Systems

[![GitHub](https://img.shields.io/badge/GitHub-FarhanUllah382-black?style=flat&logo=github)](https://github.com/FarhanUllah382)
[![Email](https://img.shields.io/badge/Email-u2024170@giki.edu.pk-blue?style=flat&logo=gmail)](mailto:u2024170@giki.edu.pk)

---

<div align="center">
⭐ If you found this project useful, please consider giving it a star!
</div>

