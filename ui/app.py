"""
FinSight RAG — Streamlit Dashboard
Multi-page app: Query Interface, Comparison Mode, Filing Browser, 
System Metrics, and Evaluation Dashboard.
"""
import streamlit as st

# Page config must be first
st.set_page_config(
    page_title="FinSight RAG — Financial Intelligence Engine",
    page_icon="💹",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for premium look
st.markdown("""
<style>
/* Dark gradient background */
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #111828 50%, #0d1117 100%);
    color: #e2e8f0;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #161b22 100%);
    border-right: 1px solid #30363d;
}

/* Header gradient text */
.gradient-text {
    background: linear-gradient(90deg, #60a5fa, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.4rem;
    font-weight: 800;
    letter-spacing: -0.5px;
}

/* Glassmorphism card */
.glass-card {
    background: rgba(255, 255, 255, 0.04);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 1.5rem;
    margin: 0.5rem 0;
}

/* Hallucination badge */
.badge-green { 
    background: linear-gradient(135deg, #065f46, #047857);
    color: #6ee7b7; border-radius: 20px; padding: 4px 14px;
    font-size: 0.85rem; font-weight: 700; display: inline-block;
}
.badge-yellow { 
    background: linear-gradient(135deg, #78350f, #92400e);
    color: #fcd34d; border-radius: 20px; padding: 4px 14px;
    font-size: 0.85rem; font-weight: 700; display: inline-block;
}
.badge-red { 
    background: linear-gradient(135deg, #7f1d1d, #991b1b);
    color: #fca5a5; border-radius: 20px; padding: 4px 14px;
    font-size: 0.85rem; font-weight: 700; display: inline-block;
}

/* Source chip */
.source-chip {
    background: rgba(96, 165, 250, 0.1);
    border: 1px solid rgba(96, 165, 250, 0.3);
    border-radius: 8px; padding: 2px 8px;
    font-family: monospace; font-size: 0.78rem;
    color: #93c5fd; display: inline-block; margin: 2px;
}

/* Metric card */
.metric-card {
    background: linear-gradient(135deg, rgba(96, 165, 250, 0.1), rgba(129, 140, 248, 0.1));
    border: 1px solid rgba(96, 165, 250, 0.2);
    border-radius: 12px; padding: 1rem; text-align: center;
}

/* Button styling */
.stButton > button {
    background: linear-gradient(135deg, #3b82f6, #8b5cf6);
    color: white; border: none; border-radius: 10px;
    font-weight: 600; padding: 0.5rem 1.5rem;
    transition: all 0.2s ease;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 15px rgba(59, 130, 246, 0.4);
}

/* Input styling */
.stTextArea textarea, .stTextInput input {
    background: rgba(255, 255, 255, 0.05) !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
}

/* Progress bar */
.stProgress > div > div {
    background: linear-gradient(90deg, #3b82f6, #8b5cf6, #c084fc);
}
</style>
""", unsafe_allow_html=True)

import requests
import json
import time
from datetime import datetime

API_BASE = "http://localhost:8000/api/v1"

def api_call(method: str, endpoint: str, **kwargs):
    """Make an API call with error handling."""
    try:
        # Increased timeout to 300s to account for Huge 72B HuggingFace models cold-starting on free API tiers
        resp = requests.request(method, f"{API_BASE}{endpoint}", timeout=300, **kwargs)
        resp.raise_for_status()
        return resp.json(), None
    except requests.exceptions.ConnectionError:
        return None, "⚠️ API server not running. Start with: `uvicorn api.main:app --reload`"
    except Exception as e:
        return None, f"API error: {str(e)}"


def clean_answer(text: str) -> str:
    """
    Remove raw internal chunk ID brackets from the LLM answer.
    The LLM is instructed to use [Source N] citations, but as a safety net
    we strip any long chunk ID patterns like [AAPL_2022_10K_item_8_chunk_808_ab648a3f]
    that may still leak through.
    Human-readable citations like [Source 1], [Source 2] are intentionally preserved.
    """
    import re
    # Match bracketed tokens that look like internal chunk IDs:
    # e.g. [AAPL_2022_10K_item_8_fin_chunk_808_ab648a3f]
    # Pattern: bracket containing word chars/underscores, at least one underscore-digit combo
    text = re.sub(r'\[[A-Z]{2,6}_\d{4}_\w+\]', '', text)
    # Clean up any double spaces left behind
    text = re.sub(r'  +', ' ', text)
    return text.strip()


# ============================================================
# Sidebar Navigation
# ============================================================
with st.sidebar:
    st.markdown('<div class="gradient-text">💹 FinSight</div>', unsafe_allow_html=True)
    st.caption("Financial Document Intelligence Engine")
    st.divider()
    
    page = st.radio(
        "Navigation",
        ["🔍 Query Interface", "📄 Upload & Ask", "📊 Comparison Mode", "📁 Filing Browser",
         "📈 System Metrics", "🧪 Evaluation Dashboard"],
        label_visibility="collapsed",
    )
    
    st.divider()
    st.markdown("**Quick Filters**")
    default_tickers = st.multiselect("Tickers", ["AAPL", "MSFT", "JPM", "GS", "BAC", "AMZN"], default=[])
    default_years = st.multiselect("Years", [2021, 2022, 2023, 2024], default=[])
    
    st.divider()
    st.markdown("**Query History**")
    if "query_history" not in st.session_state:
        st.session_state.query_history = []
    for i, hist in enumerate(st.session_state.query_history[-10:]):
        if st.button(f"↩ {hist[:40]}...", key=f"hist_{i}", width='stretch'):
            st.session_state.prefill_query = hist


# ============================================================
# PAGE: Query Interface
# ============================================================
if "🔍 Query Interface" in page:
    st.markdown('<h1 class="gradient-text">Query SEC Filings</h1>', unsafe_allow_html=True)
    st.caption("Ask natural language questions over 10-K and 10-Q filings")
    
    with st.form("query_form"):
        query_text = st.text_area(
            "Your Question",
            value=st.session_state.get("prefill_query", ""),
            placeholder="What was Apple's net revenue in fiscal year 2023? What were the main risk factors?",
            height=100,
            help="Ask any financial question about the ingested SEC filings."
        )
        
        col1, col2, col3 = st.columns(3)
        with col1:
            tickers = st.multiselect("Filter by Ticker", ["AAPL", "MSFT", "JPM", "GS", "BAC", "AMZN"], 
                                     default=default_tickers)
        with col2:
            years = st.multiselect("Filter by Year", [2021, 2022, 2023, 2024], default=default_years)
        with col3:
            filing_types = st.multiselect("Filing Type", ["10-K", "10-Q"], default=["10-K"])
        
        col4, col5 = st.columns([3, 1])
        with col4:
            enable_hallucination = st.toggle("Hallucination Detection", value=True)
        with col5:
            submitted = st.form_submit_button("🔍 Analyze", width='stretch')
    
    if submitted and query_text.strip():
        # Add to history
        st.session_state.query_history.append(query_text)
        
        # Pipeline progress
        progress_placeholder = st.empty()
        stages = ["Retrieval", "Re-ranking", "Generation", "Validation"]
        
        for i, stage in enumerate(stages):
            with progress_placeholder.container():
                st.markdown(f"**Pipeline:** {' → '.join([f'**{s}**' if j == i else s for j, s in enumerate(stages)])}")
                st.progress((i + 1) / len(stages))
            time.sleep(0.3)
        
        progress_placeholder.empty()
        
        # Make API call
        payload = {
            "query": query_text,
            "tickers": tickers if tickers else None,
            "years": years if years else None,
            "filing_types": filing_types if filing_types else None,
            "top_k": 5,
            "enable_hallucination_check": enable_hallucination,
        }
        
        with st.spinner("Analyzing filings..."):
            data, error = api_call("POST", "/query", json=payload)
        
        if error:
            st.error(error)
        elif data:
            # ─── Main Answer ───
            st.markdown("### 📝 Analysis")
            
            # Hallucination badge
            if data.get("hallucination_score") is not None:
                score = data["hallucination_score"]
                level = data.get("confidence_level", "MEDIUM")
                badge_cls = "badge-green" if score >= 80 else "badge-yellow" if score >= 60 else "badge-red"
                icon = "✅" if score >= 80 else "⚠️" if score >= 60 else "🚨"
                st.markdown(
                    f'<span class="{badge_cls}">{icon} Confidence: {level} ({score:.0f}/100)</span>',
                    unsafe_allow_html=True
                )
                st.markdown("")
            
            # Answer in glass card
            st.markdown(f'<div class="glass-card">{clean_answer(data["answer"])}</div>', unsafe_allow_html=True)
            
            # Metadata
            col1, col2, col3 = st.columns(3)
            col1.metric("Query Type", data.get("query_type", "–"))
            col2.metric("Latency", f"{data.get('latency_ms', 0)}ms")
            col3.metric("Sources Found", len(data.get("sources", [])))
            
            # ─── Source Citations ───
            if data.get("sources"):
                with st.expander("📚 Source Citations", expanded=False):
                    for src in data["sources"]:
                        st.markdown(
                            f'<span class="source-chip">{src["chunk_id"]}</span> '
                            f'**{src.get("ticker", "")} {src.get("filing_type", "")} {src.get("year", "")}** '
                            f'— {src.get("section", "").replace("_", " ").title()} '
                            f'*(relevance: {src["relevance_score"]:.3f})*',
                            unsafe_allow_html=True
                        )
                        st.caption(src["text"][:300] + "...")
                        st.divider()


# ============================================================
# PAGE: Upload & Ask
# ============================================================
elif "📄 Upload & Ask" in page:
    st.markdown('<h1 class="gradient-text">Upload & Ask</h1>', unsafe_allow_html=True)
    st.caption("Upload your own document (PDF, TXT, HTML, CSV) and ask questions about it")

    # Initialize session state for upload
    if "upload_session_id" not in st.session_state:
        st.session_state.upload_session_id = None
    if "upload_filename" not in st.session_state:
        st.session_state.upload_filename = None
    if "upload_preview" not in st.session_state:
        st.session_state.upload_preview = None
    if "upload_chunks" not in st.session_state:
        st.session_state.upload_chunks = 0

    # ─── File Upload Section ───
    st.markdown("### 📤 Step 1: Upload a Document")
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["pdf", "txt", "html", "htm", "csv"],
        help="Supported formats: PDF, TXT, HTML, CSV. Max 20 MB.",
    )

    if uploaded_file is not None:
        file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
        col_info1, col_info2, col_info3 = st.columns(3)
        col_info1.metric("File", uploaded_file.name)
        col_info2.metric("Size", f"{file_size_mb:.1f} MB")
        col_info3.metric("Type", uploaded_file.type or "unknown")

        if st.button("📥 Process Document", type="primary"):
            with st.spinner("Parsing, chunking, and embedding your document..."):
                import io
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                try:
                    resp = requests.post(f"{API_BASE}/upload", files=files, timeout=120)
                    resp.raise_for_status()
                    data = resp.json()

                    st.session_state.upload_session_id = data["session_id"]
                    st.session_state.upload_filename = data["filename"]
                    st.session_state.upload_preview = data.get("doc_preview", "")
                    st.session_state.upload_chunks = data["chunks_indexed"]

                    st.success(
                        f"Document processed! **{data['chunks_indexed']} chunks** indexed. "
                        f"Session: `{data['session_id']}`"
                    )
                except requests.exceptions.ConnectionError:
                    st.error("API server not running. Start with: `uvicorn api.main:app --reload`")
                except Exception as e:
                    st.error(f"Upload failed: {str(e)}")

    # ─── Show current session info ───
    if st.session_state.upload_session_id:
        st.divider()
        st.markdown("### 📋 Active Document")
        st.markdown(
            f'<div class="glass-card">'
            f'<strong>{st.session_state.upload_filename}</strong> &nbsp; '
            f'<span class="source-chip">session: {st.session_state.upload_session_id}</span> &nbsp; '
            f'<span class="source-chip">{st.session_state.upload_chunks} chunks</span>'
            f'<br><br><em>{st.session_state.upload_preview[:200]}...</em>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # ─── Query Section ───
        st.markdown("### 🔍 Step 2: Ask a Question")
        with st.form("upload_query_form"):
            upload_query = st.text_area(
                "Your Question",
                placeholder="What are the key findings? Summarize the main points. What financial metrics are mentioned?",
                height=100,
            )
            col_uq1, col_uq2 = st.columns([3, 1])
            with col_uq1:
                upload_hallucination = st.toggle("Hallucination Detection", value=True, key="upload_hal")
            with col_uq2:
                upload_submitted = st.form_submit_button("🔍 Ask", width='stretch')

        if upload_submitted and upload_query.strip():
            # Add to history
            st.session_state.query_history.append(f"[Upload] {upload_query}")

            payload = {
                "query": upload_query,
                "session_id": st.session_state.upload_session_id,
                "top_k": 5,
                "enable_hallucination_check": upload_hallucination,
            }

            with st.spinner("Searching your document and generating answer..."):
                data, error = api_call("POST", "/upload/query", json=payload)

            if error:
                st.error(error)
            elif data:
                # ─── Answer ───
                st.markdown("### 📝 Answer")

                # Hallucination badge
                if data.get("hallucination_score") is not None:
                    score = data["hallucination_score"]
                    level = data.get("confidence_level", "MEDIUM")
                    badge_cls = "badge-green" if score >= 80 else "badge-yellow" if score >= 60 else "badge-red"
                    icon = "✅" if score >= 80 else "⚠️" if score >= 60 else "🚨"
                    st.markdown(
                        f'<span class="{badge_cls}">{icon} Confidence: {level} ({score:.0f}/100)</span>',
                        unsafe_allow_html=True,
                    )
                    st.markdown("")

                st.markdown(f'<div class="glass-card">{clean_answer(data["answer"])}</div>', unsafe_allow_html=True)

                # Metadata
                col_m1, col_m2 = st.columns(2)
                col_m1.metric("Query Type", data.get("query_type", "—"))
                col_m2.metric("Latency", f"{data.get('latency_ms', 0)}ms")

                # Sources
                if data.get("sources"):
                    with st.expander("📚 Source Excerpts from Your Document", expanded=False):
                        for src in data["sources"]:
                            st.markdown(
                                f'<span class="source-chip">{src["chunk_id"]}</span> '
                                f'— {src.get("section", "").replace("_", " ").title()} '
                                f'*(relevance: {src["relevance_score"]:.3f})*',
                                unsafe_allow_html=True,
                            )
                            st.caption(src["text"][:400] + "...")
                            st.divider()
    else:
        st.info("Upload a document above to get started. You can then ask any question about its contents.")


# ============================================================
# PAGE: Comparison Mode
# ============================================================
elif "📊 Comparison Mode" in page:
    st.markdown('<h1 class="gradient-text">Comparison Mode</h1>', unsafe_allow_html=True)
    st.caption("Compare financials across companies or fiscal years")
    
    with st.form("compare_form"):
        compare_query = st.text_area(
            "Comparison Query",
            placeholder="Compare Apple and Microsoft gross margins from 2021 to 2023",
            height=80,
        )
        col1, col2 = st.columns(2)
        with col1:
            comp_tickers = st.multiselect("Companies to Compare", ["AAPL", "MSFT", "JPM", "GS", "BAC"], 
                                          default=["AAPL", "MSFT"])
        with col2:
            comp_years = st.multiselect("Years", [2021, 2022, 2023, 2024], default=[2022, 2023])
        
        submitted_compare = st.form_submit_button("📊 Compare", width='stretch')
    
    if submitted_compare and compare_query.strip():
        payload = {
            "query": compare_query,
            "tickers": comp_tickers if comp_tickers else None,
            "years": comp_years if comp_years else None,
        }
        
        with st.spinner("Running parallel analysis..."):
            data, error = api_call("POST", "/compare", json=payload)
        
        if error:
            st.error(error)
        elif data:
            st.markdown("### 📊 Comparison Results")
            
            # Side-by-side display
            if data.get("entities"):
                entities = data["entities"]
                cols = st.columns(len(entities))
                for i, entity in enumerate(entities):
                    with cols[i]:
                        st.markdown(f"**{entity}**")
                        table_data = data.get("comparison_table", {})
                        if isinstance(table_data, dict) and entity in table_data:
                            for metric, value in table_data[entity].items():
                                st.metric(metric, value)
            
            # Delta indicators
            if data.get("deltas"):
                st.markdown("#### 📈 Delta Analysis")
                delta_cols = st.columns(min(len(data["deltas"]), 4))
                for i, (metric, delta) in enumerate(data["deltas"].items()):
                    with delta_cols[i % len(delta_cols)]:
                        pct = delta.get("pct_change", "N/A")
                        direction = delta.get("direction", "")
                        delta_val = float(pct.replace('+', '').replace('%', '')) if pct != "N/A" else 0
                        st.metric(metric.title(), pct, delta=delta_val)
            
            # Narrative
            st.markdown("### 📝 Analysis")
            st.markdown(f'<div class="glass-card">{clean_answer(data["narrative"])}</div>', unsafe_allow_html=True)
            st.metric("Latency", f"{data.get('latency_ms', 0)}ms")


# ============================================================
# PAGE: Filing Browser
# ============================================================
elif "📁 Filing Browser" in page:
    st.markdown('<h1 class="gradient-text">Filing Browser</h1>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("🔄 Refresh"):
            st.rerun()
    
    data, error = api_call("GET", "/filings")
    if error:
        st.error(error)
    elif data:
        filings = data.get("filings", [])
        st.info(f"**{data['total']} total filings** indexed")
        
        if filings:
            import pandas as pd
            df = pd.DataFrame(filings)
            df = df[["ticker", "company_name", "filing_type", "year", "chunk_count", "is_indexed", "ingested_at"]]
            df.columns = ["Ticker", "Company", "Type", "Year", "Chunks", "Indexed", "Ingested At"]
            st.dataframe(df, width='stretch', hide_index=True)
        else:
            st.warning("No filings ingested yet. Use the Ingest API or run `scripts/ingest_demo.py`")
    
    st.divider()
    st.markdown("### ➕ Ingest New Filing")
    with st.form("ingest_form"):
        ingest_ticker = st.text_input("Ticker Symbol", placeholder="AAPL")
        ingest_years = st.multiselect("Years", [2021, 2022, 2023, 2024])
        ingest_types = st.multiselect("Filing Types", ["10-K", "10-Q"], default=["10-K"])
        if st.form_submit_button("📥 Ingest"):
            if ingest_ticker:
                with st.spinner(f"Ingesting {ingest_ticker} filings..."):
                    payload = {"ticker": ingest_ticker, "years": ingest_years or None, "filing_types": ingest_types}
                    resp, err = api_call("POST", "/ingest", json=payload)
                if err:
                    st.error(err)
                elif resp:
                    st.success(f"✅ Ingested {resp['filings_processed']} filings, {resp['chunks_indexed']} chunks")


# ============================================================
# PAGE: System Metrics
# ============================================================
elif "📈 System Metrics" in page:
    st.markdown('<h1 class="gradient-text">System Metrics</h1>', unsafe_allow_html=True)
    
    health, _ = api_call("GET", "/health")
    metrics, _ = api_call("GET", "/metrics")
    
    if health:
        st.markdown("### 🩺 System Health")
        cols = st.columns(3)
        services = [
            ("ChromaDB", health.get("chromadb", {}).get("status")),
            ("LLM API", health.get("llm", {}).get("status")),
            ("Database", health.get("database", {}).get("status")),
        ]
        for col, (name, status) in zip(cols, services):
            with col:
                icon = "✅" if status == "healthy" else "❌"
                st.metric(name, f"{icon} {status or 'unknown'}")
    
    if metrics:
        st.divider()
        st.markdown("### 📊 Query Statistics")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Queries", metrics.get("total_queries", 0))
        col2.metric("Avg Latency", f"{metrics.get('avg_latency_ms', 0):.0f}ms")
        score = metrics.get("avg_hallucination_score")
        col3.metric("Avg Confidence", f"{score:.0f}/100" if score else "N/A")
        
        if metrics.get("collection_sizes"):
            st.markdown("### 🗄️ Vector Store")
            for coll, count in metrics["collection_sizes"].items():
                st.metric(coll, f"{count:,} chunks")


# ============================================================
# PAGE: Evaluation Dashboard
# ============================================================
elif "🧪 Evaluation Dashboard" in page:
    st.markdown('<h1 class="gradient-text">Evaluation Dashboard</h1>', unsafe_allow_html=True)
    st.info("Run RAGAS evaluation on the golden 50-question dataset to measure pipeline quality.")
    
    if st.button("▶️ Run RAGAS Evaluation", type="primary"):
        with st.spinner("Running evaluation (this may take several minutes)..."):
            try:
                import subprocess
                result = subprocess.run(
                    ["python", "tests/evaluation/ragas_eval.py"],
                    capture_output=True, text=True, timeout=300
                )
                if result.returncode == 0:
                    st.success("Evaluation completed!")
                    st.code(result.stdout)
                else:
                    st.error(f"Evaluation failed:\n{result.stderr}")
            except Exception as e:
                st.error(f"Error: {e}")
    
    st.divider()
    st.markdown("### 🎯 Target Metrics")
    metrics_data = {
        "Metric": ["Answer Faithfulness", "Context Recall", "Hallucination Rate", "Answer Relevancy", "Context Precision"],
        "Target": ["≥ 85%", "≥ 80%", "< 10%", "≥ 80%", "≥ 70%"],
        "Status": ["—", "—", "—", "—", "—"],
    }
    import pandas as pd
    st.dataframe(pd.DataFrame(metrics_data), width='stretch', hide_index=True)
