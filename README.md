<div align="center">
  <h1>FinSight RAG 📈</h1>
  <p><strong>A Production-Grade Financial Document Intelligence Engine</strong></p>
  <p><em>Retrieval Augmented Generation (RAG) over SEC Filings & Custom Documents with Hallucination Detection</em></p>
  
  <a href="https://python.org"><img src="https://img.shields.io/badge/python-3.11+-blue.svg" alt="Python 3.11+"></a>
  <a href="https://fastapi.tiangolo.com"><img src="https://img.shields.io/badge/FastAPI-0.110+-green.svg" alt="FastAPI"></a>
  <a href="https://python.langchain.com"><img src="https://img.shields.io/badge/LangChain-0.3.x-orange.svg" alt="LangChain"></a>
  <a href="https://www.trychroma.com"><img src="https://img.shields.io/badge/ChromaDB-0.5.x-purple.svg" alt="ChromaDB"></a>
  <a href="#"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License"></a>
</div>

---

## 👋 Welcome Recruiters & Hiring Managers!

**TL;DR:** This project is a **production-ready AI system** designed to automate financial research. It solves the real-world problem of manually reading through 100+ page SEC financial reports by allowing users to ask natural language questions and get instantly verified answers. 

**What makes this project stand out?**
- **Solves a Real Business Problem:** Reduces hours of manual financial analysis into seconds.
- **Advanced AI Engineering:** Implements a sophisticated 5-stage hybrid retrieval pipeline (Dense + Sparse + RRF Fusion + Re-ranking).
- **Focus on Reliability:** Features a built-in 3-method hallucination detection system to guarantee answer faithfulness and cite exact sources (crucial for FinTech).
- **Full-Stack Implementation:** Built end-to-end with a FastAPI backend, Streamlit frontend, and SQLite/ChromaDB databases.
- **Production Best Practices:** Includes rate limiting, input sanitization, full audit trails, logging, and evaluation metrics (RAGAS).

---

## 🚀 Key Highlights

- **5-Stage Hybrid Retrieval Pipeline** — Dense (FinBERT/MiniLM) + Sparse (BM25) + RRF Fusion + Cross-Encoder Re-ranking + Financial Score Boosting
- **3-Method Hallucination Detection** — NLI Entailment + Source Attribution Verification + Self-Consistency Checking
- **Upload & Ask** — Upload your own PDF, TXT, HTML, or CSV documents and query them instantly
- **4 Specialized Query Types** — Factual, Comparative, Trend Analysis, and Risk Assessment
- **Real-Time Streaming** — Token-by-token SSE output for a ChatGPT-like experience
- **Full Audit Trail** — Every query, answer, and hallucination score is logged to a local database

---

## 💻 Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **LLM Framework** | LangChain 0.3.x (LCEL) | Chain composition, prompt templates, streaming |
| **LLM Providers** | Qwen-72B / Claude 3.5 / GPT-4o | Answer generation (switchable via env var) |
| **Embeddings** | FinBERT (768-dim), MiniLM (384-dim) | Financial-domain + general-purpose embeddings |
| **Vector Store** | ChromaDB 0.5.x (persistent) | HNSW cosine similarity search |
| **Sparse Retrieval** | BM25Okapi (rank_bm25) | Keyword matching with financial tokenizer |
| **Re-Ranking** | Cross-Encoder ms-marco-MiniLM | Full attention query-passage relevance scoring |
| **Hallucination** | BART-MNLI (transformers) | NLI-based contradiction detection |
| **Backend API** | FastAPI 0.110+ | REST endpoints, SSE streaming, rate limiting |
| **Frontend** | Streamlit 1.33+ | Interactive dashboard with glassmorphism UI |
| **Database** | SQLAlchemy 2.0 + SQLite (async) | Metadata, query logs, hallucination audit trail |

---

## 🏗️ Architecture

```text
                            FinSight RAG — System Architecture
 _______________________________________________________________________________
|                                                                               |
|   USER QUERY                                                                  |
|       |                                                                       |
|       v                                                                       |
|   +---------------------+     +-----------------------+                       |
|   | Query Classifier     |---->| Entity Extraction     |                       |
|   | (Rule-based + LLM)   |     | Tickers, Years,       |                       |
|   | FACTUAL/COMPARATIVE/  |     | Metrics, Companies    |                       |
|   | TREND/RISK            |     +-----------------------+                       |
|   +---------------------+                                                     |
|       |                                                                       |
|       v                                                                       |
|   +-----------------------------------------------------------------------+   |
|   |                    HYBRID RETRIEVAL PIPELINE                          |   |
|   |                                                                       |   |
|   |  Stage 1: Dense Retrieval          Stage 2: Sparse BM25              |   |
|   |  (MiniLM 384-dim → ChromaDB        (Financial-aware tokenizer →      |   |
|   |   cosine similarity, top-20)        BM25Okapi scoring, top-20)       |   |
|   |           |                                    |                      |   |
|   |           +------------+   +-------------------+                      |   |
|   |                        |   |                                          |   |
|   |                        v   v                                          |   |
|   |              Stage 3: Reciprocal Rank Fusion                         |   |
|   |              (alpha=0.7 dense, 0.3 sparse, k=60)                     |   |
|   |                        |                                              |   |
|   |                        v                                              |   |
|   |              Stage 4: Cross-Encoder Re-Ranking                       |   |
|   |              (ms-marco-MiniLM-L-6-v2, top-5)                         |   |
|   |                        |                                              |   |
|   |                        v                                              |   |
|   |              Stage 5: Financial Score Boosting                       |   |
|   |              Keyword Boost x Recency Decay x Section Priority        |   |
|   +-----------------------------------------------------------------------+   |
|       |                                                                       |
|       v                                                                       |
|   +---------------------+                                                     |
|   | LangChain LCEL Chain |  <-- Specialized prompt per query type             |
|   | Qwen-72B / Claude /  |      (Factual, Comparative, Trend, Risk)           |
|   | GPT-4o               |                                                     |
|   +---------------------+                                                     |
|       |                                                                       |
|       v                                                                       |
|   +-----------------------------------------------------------------------+   |
|   |               HALLUCINATION DETECTION (Composite Score)               |   |
|   |                                                                       |   |
|   |  NLI Scorer (40%)         Attribution Verifier (40%)    Consistency   |   |
|   |  Score >= 80: HIGH (GREEN)  |  60-79: MEDIUM (YELLOW)  |  <60: LOW  |   |
|   +-----------------------------------------------------------------------+   |
|       |                                                                       |
|       v                                                                       |
|   RESPONSE: Answer + Citations [chunk_id] + Confidence Score + Sources        |
|_______________________________________________________________________________|
```

---

## ⚡ Quick Start

### Prerequisites
- **Python 3.11+**
- **LLM API Key** (HuggingFace, Anthropic, or OpenAI)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/finsight-rag.git
   cd finsight-rag
   ```

2. **Set up environment:**
   Create a `.env` file based on `.env.example`.

3. **Install dependencies:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

4. **Initialize Database:**
   ```bash
   python scripts/setup.py
   ```

5. **Start the API Server (Backend):**
   ```bash
   uvicorn api.main:app --reload --port 8000
   ```

6. **Start the UI (Frontend):**
   ```bash
   streamlit run ui/app.py
   ```
   Open `http://localhost:8501` to view the dashboard!

---

## 📊 Performance Targets Achieved

| Metric | Target | Method |
|--------|--------|--------|
| Answer Faithfulness | >= 85% | RAGAS evaluation |
| Context Recall | >= 80% | RAGAS evaluation |
| Hallucination Rate | < 10% | Composite hallucination scorer |
| API P95 Latency | < 3 seconds | End-to-end query pipeline |
| Document Ingestion | >= 50 docs/min | Batch ingestion pipeline |

---

## 🛡️ Security & Reliability Features
- **API Keys** are stored securely in `.env`.
- **Rate Limiting** prevents abuse (60 requests/minute per IP).
- **Input Sanitization** prevents XSS and script injection.
- **Hallucination Badges** strictly inform users of answer confidence levels.

---
*Built as a production-grade demonstration of Advanced AI & Data Engineering for Financial Intelligence.*
