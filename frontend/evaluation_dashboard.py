"""
Evaluation dashboard component for the Knowledge Copilot application.

Provides two tabbed views:
  1. **RAGAS Evaluation** – Run standardised RAG quality metrics on a set
     of question/ground-truth pairs and visualise results.
  2. **LLM vs RAG Comparison** – Side-by-side comparison of direct LLM
     answers versus Hybrid RAG answers with metric overlays.

Uses Plotly for charts and Streamlit's native widgets for layout.
"""

import json
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Any, Optional

# --- Backend imports ---
from datetime import datetime
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.pageindex_retriever import PageIndexRetriever
from retrieval.semantic_retriever import SemanticRetriever
from llm.groq_llm import get_groq_llm, generate_answer, generate_direct_answer
from evaluation.ragas_evaluator import (
    evaluate_rag,
    format_results_dataframe,
    RAGAS_AVAILABLE,
)
from evaluation.comparison import run_comparison
from evaluation.benchmark_suite import FourWayBenchmarkRunner
from workflow.graph import run_adaptive_rag
from utils.helpers import format_time


# ---------------------------------------------------------------------------
# Custom CSS for the dashboard
# ---------------------------------------------------------------------------
EVAL_CSS = """
<style>
    /* ── Tab panel ───────────────────────────────────────────── */
    .eval-tab-panel {
        padding: 0.5rem 0;
    }

    /* ── Score badge ─────────────────────────────────────────── */
    .score-badge {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .score-badge.good   { background: rgba(74,222,128,0.15); color: #4ade80; }
    .score-badge.medium { background: rgba(250,204,21,0.15); color: #facc15; }
    .score-badge.poor   { background: rgba(248,113,113,0.15); color: #f87171; }

    /* ── Comparison card ─────────────────────────────────────── */
    .comparison-answer-card {
        background: rgba(108, 99, 255, 0.05);
        border: 1px solid rgba(108, 99, 255, 0.15);
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 0.8rem;
        min-height: 160px;
    }
    .comparison-answer-card h4 {
        margin: 0 0 0.5rem 0;
        color: #9d99ff;
        font-size: 0.9rem;
    }

    /* ── Improvement badge ───────────────────────────────────── */
    .improvement-positive { color: #4ade80; font-weight: 600; }
    .improvement-negative { color: #f87171; font-weight: 600; }

    /* ── RAGAS specific styles ─────────────────────────────────── */
    .ragas-guide-box {
        background: linear-gradient(135deg, rgba(108, 99, 255, 0.08) 0%, rgba(20, 24, 41, 0.6) 100%);
        border: 1px solid rgba(108, 99, 255, 0.25);
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1.2rem;
    }
    .ragas-metric-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(108, 99, 255, 0.15);
        border-radius: 10px;
        padding: 0.9rem;
        height: 100%;
    }
    .ragas-metric-card h5 {
        margin: 0 0 0.35rem 0;
        color: #b0adff;
        font-size: 0.88rem;
        font-weight: 600;
    }
    .ragas-metric-card p {
        margin: 0;
        color: rgba(255, 255, 255, 0.72);
        font-size: 0.78rem;
        line-height: 1.45;
    }
    .ragas-status-bar {
        display: flex;
        gap: 0.6rem;
        flex-wrap: wrap;
        margin-bottom: 1rem;
    }
    .ragas-status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        background: rgba(108, 99, 255, 0.10);
        border: 1px solid rgba(108, 99, 255, 0.22);
        border-radius: 20px;
        padding: 0.28rem 0.75rem;
        font-size: 0.76rem;
        color: #d1cfff;
    }
    .ragas-status-pill.success {
        background: rgba(74, 222, 128, 0.10);
        border-color: rgba(74, 222, 128, 0.3);
        color: #4ade80;
    }
    .ragas-status-pill.warning {
        background: rgba(250, 204, 21, 0.10);
        border-color: rgba(250, 204, 21, 0.3);
        color: #facc15;
    }
    .ragas-kpi-card {
        background: rgba(20, 24, 41, 0.85);
        border: 1px solid rgba(108, 99, 255, 0.2);
        border-radius: 10px;
        padding: 1rem 0.8rem;
        text-align: center;
    }
    .ragas-kpi-title {
        color: #9d99ff;
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.4rem;
        font-weight: 600;
    }
    .ragas-kpi-val {
        font-size: 1.5rem;
        font-weight: 700;
        color: #ffffff;
    }
    .ragas-kpi-target {
        font-size: 0.68rem;
        color: rgba(255, 255, 255, 0.5);
        margin-top: 0.3rem;
    }
</style>
"""

# Sample evaluation data for quick testing
SAMPLE_EVAL_DATA: List[Dict[str, str]] = [
    {
        "question": "What are the main components of a Retrieval Augmented Generation system?",
        "ground_truth": "A RAG system consists of a retriever that fetches relevant documents from a knowledge base, and a generator (typically a large language model) that produces answers conditioned on both the query and the retrieved context.",
    },
    {
        "question": "How does BM25 keyword search work?",
        "ground_truth": "BM25 is a probabilistic ranking function that scores documents based on term frequency, inverse document frequency, and document length normalization. It extends TF-IDF with saturation of term frequency and document length penalization.",
    },
    {
        "question": "What is the purpose of text chunking in RAG pipelines?",
        "ground_truth": "Text chunking splits large documents into smaller, manageable pieces that can be individually embedded and retrieved. This ensures the retriever can find the most relevant portion of a document rather than returning entire documents.",
    },
]

# Standard benchmark cases for 4-Way Retrieval Benchmark
DEFAULT_BENCHMARK_CASES: List[Dict[str, str]] = [
    {
        "question": "What is the core architecture and methodology described in the document?",
        "ground_truth": "The core architecture uses multi-stage retrieval combining dense vector search, sparse keyword indexing, and structure-aware navigation.",
    },
    {
        "question": "How does BM25 or keyword frequency ranking function in retrieval?",
        "ground_truth": "BM25 scores documents based on term frequency, inverse document frequency, and document length normalization to match exact keywords.",
    },
    {
        "question": "What are the section headings, outlines, or structural divisions in the document?",
        "ground_truth": "The document contains numbered sections, titles, and hierarchical outlines capturing key concepts and conclusions.",
    },
    {
        "question": "How does hybrid fusion combine dense and sparse search rankings?",
        "ground_truth": "Hybrid retrieval merges candidate rankings using reciprocal rank fusion to balance semantic relevance with lexical precision.",
    },
]


def _score_badge(score: float) -> str:
    """Return an HTML score badge with colour based on threshold."""
    if score >= 0.8:
        cls = "good"
    elif score >= 0.5:
        cls = "medium"
    else:
        cls = "poor"
    return f'<span class="score-badge {cls}">{score:.2f}</span>'


def _create_radar_chart(
    metrics: Dict[str, float],
    title: str = "RAGAS Metrics",
    color: str = "rgba(108, 99, 255, 0.7)",
    fill_color: str = "rgba(108, 99, 255, 0.15)",
) -> go.Figure:
    """
    Create a Plotly radar (polar) chart for a set of named metrics.

    Args:
        metrics: Mapping of metric-name → score (0-1).
        title: Chart title.
        color: Line colour.
        fill_color: Fill colour.
    """
    categories = list(metrics.keys())
    values = list(metrics.values())
    # Close the polygon
    categories.append(categories[0])
    values.append(values[0])

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=values,
            theta=categories,
            fill="toself",
            fillcolor=fill_color,
            line=dict(color=color, width=2),
            name=title,
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                visible=True, range=[0, 1], gridcolor="rgba(108,99,255,0.1)"
            ),
            angularaxis=dict(gridcolor="rgba(108,99,255,0.1)"),
        ),
        showlegend=True,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#FAFAFA"),
        title=dict(text=title, font=dict(size=14)),
        margin=dict(l=60, r=60, t=60, b=40),
        height=380,
    )
    return fig


def _create_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str = "",
    color: str = "#6C63FF",
) -> go.Figure:
    """Create a styled Plotly bar chart."""
    fig = px.bar(
        df,
        x=x_col,
        y=y_col,
        title=title,
        color_discrete_sequence=[color],
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#FAFAFA"),
        xaxis=dict(gridcolor="rgba(108,99,255,0.08)"),
        yaxis=dict(gridcolor="rgba(108,99,255,0.08)", range=[0, 1]),
        margin=dict(l=40, r=20, t=50, b=40),
        height=350,
    )
    return fig


def _create_grouped_bar_chart(
    df: pd.DataFrame,
    title: str = "",
) -> go.Figure:
    """Create a grouped bar chart comparing two methods across metrics."""
    fig = go.Figure()

    if "Direct LLM" in df.columns:
        fig.add_trace(
            go.Bar(
                name="Direct LLM",
                x=df["Metric"],
                y=df["Direct LLM"],
                marker_color="rgba(248, 113, 113, 0.7)",
            )
        )
    if "Hybrid RAG" in df.columns:
        fig.add_trace(
            go.Bar(
                name="Hybrid RAG",
                x=df["Metric"],
                y=df["Hybrid RAG"],
                marker_color="rgba(108, 99, 255, 0.7)",
            )
        )

    fig.update_layout(
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#FAFAFA"),
        yaxis=dict(range=[0, 1], gridcolor="rgba(108,99,255,0.08)"),
        xaxis=dict(gridcolor="rgba(108,99,255,0.08)"),
        title=dict(text=title, font=dict(size=14)),
        margin=dict(l=40, r=20, t=50, b=40),
        height=380,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Tab renderers
# ---------------------------------------------------------------------------

def _render_ragas_tab(settings: Dict[str, Any]) -> None:
    """Render the RAGAS Evaluation tab contents with clean metrics, pipeline selection, and status."""
    st.markdown("### 📊 RAGAS Evaluation Suite")
    st.caption(
        "Automated Retrieval-Augmented Generation Assessment grounded in factual precision, "
        "relevancy, and context retrieval quality across your RAGNEXUS knowledge base."
    )

    # ── Educational Guide ───────────────────────────────────────
    with st.expander("📘 Understanding RAGAS Metrics in RAGNEXUS", expanded=False):
        st.markdown(
            """
            <div class="ragas-guide-box">
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 0.8rem; margin-bottom: 0.5rem;">
                    <div class="ragas-metric-card">
                        <h5>🎯 Faithfulness</h5>
                        <p><strong>Hallucination Check:</strong> Are all claims in the generated response derived strictly from the retrieved chunks? Validates RAGNEXUS grounding verification.</p>
                    </div>
                    <div class="ragas-metric-card">
                        <h5>🎯 Answer Relevancy</h5>
                        <p><strong>Query Alignment:</strong> Does the response directly address the user's question without extraneous filler or drift? Validates query rewriting.</p>
                    </div>
                    <div class="ragas-metric-card">
                        <h5>🎯 Context Precision</h5>
                        <p><strong>Signal vs. Noise:</strong> Did the retriever rank the most relevant chunks near the top (Rank 1–2)? Validates router and RRF ranking.</p>
                    </div>
                    <div class="ragas-metric-card">
                        <h5>🎯 Context Recall</h5>
                        <p><strong>Completeness:</strong> Did the retrieved chunks capture all essential facts required by the expected ground truth?</p>
                    </div>
                </div>
                <div style="font-size: 0.74rem; color: #9d99ff; text-align: right; margin-top: 0.4rem;">
                    Standard Target Benchmark: <strong>≥ 0.80</strong> across all metrics for high-trust RAG systems.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── System Readiness Status Bar ─────────────────────────────
    docs_ready = bool(st.session_state.get("documents_processed"))
    num_chunks = st.session_state.get("num_chunks", 0)
    api_key = settings.get("api_key", "")
    model_name = settings.get("model_name", "Groq LLM")

    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        if docs_ready:
            st.markdown(f'<span class="ragas-status-pill success">📄 Indexed Chunks: {num_chunks}</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="ragas-status-pill warning">⚠️ No Documents Processed</span>', unsafe_allow_html=True)

    with col_s2:
        if api_key:
            st.markdown(f'<span class="ragas-status-pill success">🤖 Groq: {model_name[:20]}</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="ragas-status-pill warning">⚠️ Missing Groq API Key</span>', unsafe_allow_html=True)

    with col_s3:
        if RAGAS_AVAILABLE:
            st.markdown('<span class="ragas-status-pill success">⚖️ RAGAS Engine: Ready</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="ragas-status-pill warning">⚖️ RAGAS: Fallback Mode</span>', unsafe_allow_html=True)

    st.markdown("<hr style='margin: 0.8rem 0; border-color: rgba(108,99,255,0.15);'>", unsafe_allow_html=True)

    # ── Pipeline / Strategy Selection ───────────────────────────
    st.markdown("##### 1. Select Pipeline to Evaluate")
    pipeline_mode = st.selectbox(
        "Retrieval Pipeline",
        options=[
            "Adaptive LangGraph Workflow (Self-Correction & Multi-Signal Router)",
            "Hybrid Fusion (Dense FAISS + Sparse BM25 via RRF)",
            "PageIndex (Structure-Aware / Vectorless)",
            "Dense Vector Search (FAISS)",
            "Sparse Keyword Search (BM25)",
        ],
        index=0,
        help="Choose which RAGNEXUS retrieval engine to evaluate against the ground-truth dataset.",
    )

    # ── Evaluation Dataset Input ────────────────────────────────
    st.markdown("##### 2. Evaluation Dataset")
    input_tab1, input_tab2, input_tab3 = st.tabs(["📋 Standard Samples", "📁 Upload JSON", "✏️ Single Test Case"])

    eval_data: Optional[List[Dict[str, str]]] = None

    with input_tab1:
        st.caption("Load 3 curated evaluation questions covering RAG components, BM25 keyword matching, and text chunking.")
        if st.button("📋 Load Standard Sample Cases", use_container_width=True, key="btn_load_ragas_samples"):
            eval_data = SAMPLE_EVAL_DATA
            st.session_state["eval_data"] = eval_data
            st.success(f"Loaded {len(SAMPLE_EVAL_DATA)} standard test questions.")

    with input_tab2:
        st.caption('Upload custom JSON formatted as: `[{"question": "...", "ground_truth": "..."}]`')
        uploaded = st.file_uploader(
            "Upload evaluation JSON",
            type=["json"],
            key="ragas_file_upload",
            label_visibility="collapsed",
        )
        if uploaded:
            try:
                uploaded_data = json.load(uploaded)
                if isinstance(uploaded_data, list) and len(uploaded_data) > 0 and "question" in uploaded_data[0]:
                    eval_data = uploaded_data
                    st.session_state["eval_data"] = eval_data
                    st.success(f"Loaded **{len(eval_data)}** evaluation pairs from `{uploaded.name}`.")
                else:
                    st.error("Invalid JSON format. Expected list of dicts with 'question' and 'ground_truth'.")
            except Exception as exc:
                st.error(f"Error reading JSON file: {exc}")

    with input_tab3:
        st.caption("Quickly test a single question and reference ground truth without uploading files.")
        with st.form("single_test_case_form"):
            single_q = st.text_input("Test Question", placeholder="e.g. What is the main purpose of PageIndex retrieval?")
            single_gt = st.text_area("Expected Ground Truth", placeholder="e.g. PageIndex navigates hierarchical document structure using outlines and page boundaries without vector search.")
            add_single = st.form_submit_button("Set as Active Test Case")
            if add_single:
                if single_q.strip() and single_gt.strip():
                    eval_data = [{"question": single_q.strip(), "ground_truth": single_gt.strip()}]
                    st.session_state["eval_data"] = eval_data
                    st.success("Set single custom test case as active!")
                else:
                    st.warning("Please provide both a question and expected ground truth.")

    # Retrieve from session state if previously loaded
    if eval_data is None:
        eval_data = st.session_state.get("eval_data")

    if not eval_data:
        st.info("💡 Select an evaluation dataset above (Samples, Upload JSON, or Single Case) to begin.")
        return

    # Preview active evaluation dataset
    with st.expander(f"👀 View Active Dataset ({len(eval_data)} questions)", expanded=False):
        df_preview = pd.DataFrame(eval_data)
        st.dataframe(df_preview, use_container_width=True, hide_index=True)

    # ── Run Evaluation Button ───────────────────────────────────
    st.markdown("##### 3. Execute Assessment")
    run_col, clear_col = st.columns([4, 1])
    with run_col:
        run_clicked = st.button("🚀 Run RAGAS Evaluation", type="primary", key="btn_run_ragas_exec", use_container_width=True)
    with clear_col:
        if st.button("🔄 Reset", use_container_width=True, key="btn_reset_ragas"):
            if "ragas_results" in st.session_state:
                del st.session_state["ragas_results"]
            st.rerun()

    if not run_clicked:
        if "ragas_results" in st.session_state:
            _display_ragas_results(st.session_state["ragas_results"], pipeline_mode=pipeline_mode)
        return

    # Pre-flight validations
    if not docs_ready:
        st.warning("⚠️ Please upload and process documents in the sidebar first.")
        return
    if not api_key:
        st.warning("⚠️ Please provide a Groq API key in the sidebar under Model Settings.")
        return

    # Execute evaluation pipeline
    progress_bar = st.progress(0, text="Initializing evaluation...")
    results: List[Dict[str, Any]] = []
    total = len(eval_data)
    top_k = settings.get("top_k", 5)

    llm = get_groq_llm(model_name=settings.get("model_name", ""), api_key=api_key)

    # Prepare retrievers
    faiss_idx = st.session_state.get("faiss_index")
    semantic_ret = SemanticRetriever(faiss_idx) if faiss_idx else None
    keyword_ret = st.session_state.get("keyword_retriever")
    pageindex_ret = st.session_state.get("pageindex_retriever")
    hybrid_ret = (
        HybridRetriever(semantic_retriever=semantic_ret, keyword_retriever=keyword_ret)
        if semantic_ret and keyword_ret
        else None
    )

    for i, item in enumerate(eval_data):
        progress_bar.progress(
            int((i / total) * 75),
            text=f"Evaluating question {i + 1}/{total} via {pipeline_mode[:25]}…",
        )
        q = item.get("question", "")
        gt = item.get("ground_truth", "")

        try:
            if "Adaptive LangGraph" in pipeline_mode:
                final_state = run_adaptive_rag(
                    query=q,
                    semantic_retriever=semantic_ret,
                    keyword_retriever=keyword_ret,
                    pageindex_retriever=pageindex_ret,
                    hybrid_retriever=hybrid_ret,
                    llm=llm,
                    max_retries=2,
                )
                answer = final_state.get("answer", "")
                context_docs = final_state.get("retrieved_chunks", [])
            elif "PageIndex" in pipeline_mode and pageindex_ret:
                ret_results = pageindex_ret.retrieve(q, top_k=top_k)
                context_docs = [r["document"] for r in ret_results if "document" in r]
                answer, _ = generate_answer(q, context_docs, llm)
            elif "Vector" in pipeline_mode and semantic_ret:
                ret_results = semantic_ret.retrieve(q, top_k=top_k)
                context_docs = [r["document"] for r in ret_results if "document" in r]
                answer, _ = generate_answer(q, context_docs, llm)
            elif "BM25" in pipeline_mode and keyword_ret:
                ret_results = keyword_ret.retrieve(q, top_k=top_k)
                context_docs = [r["document"] for r in ret_results if "document" in r]
                answer, _ = generate_answer(q, context_docs, llm)
            else:
                # Default to Hybrid
                if hybrid_ret:
                    ret_results, _ = hybrid_ret.retrieve(q, top_k=top_k)
                    context_docs = [r["document"] for r in ret_results if "document" in r]
                else:
                    context_docs = []
                answer, _ = generate_answer(q, context_docs, llm)

            results.append({
                "question": q,
                "answer": answer,
                "ground_truth": gt,
                "contexts": [d.page_content for d in context_docs if hasattr(d, "page_content")],
                "context_metadata": [d.metadata for d in context_docs if hasattr(d, "metadata")],
            })
        except Exception as exc:
            st.error(f"Error processing question {i + 1}: {exc}")

    progress_bar.progress(85, text="Computing RAGAS assessment metrics...")

    try:
        ragas_output = evaluate_rag(results, llm=llm)
    except Exception as exc:
        progress_bar.empty()
        st.error(f"RAGAS evaluation failed: {exc}")
        return

    progress_bar.progress(100, text="✅ Evaluation complete!")
    st.session_state["ragas_results"] = ragas_output
    _display_ragas_results(ragas_output, pipeline_mode=pipeline_mode)


def _display_ragas_results(ragas_results: Any, pipeline_mode: str = "Evaluated Pipeline") -> None:
    """Render RAGAS evaluation results with KPI scorecards, charts, tables, and inspection."""
    st.markdown("---")
    st.markdown(f"#### 📈 Assessment Results — *{pipeline_mode[:45]}*")

    if not isinstance(ragas_results, dict):
        st.warning("Invalid results format returned.")
        return

    aggregate = ragas_results.get("aggregate", {})
    per_question = ragas_results.get("per_question", [])
    ragas_available = ragas_results.get("ragas_available", False)
    status = ragas_results.get("status", "unknown")
    warning_msg = ragas_results.get("warning") or ragas_results.get("error_message")

    # ── Notification if automated scoring unavailable ──────────
    if not ragas_available or status == "unavailable":
        st.info(
            "ℹ️ **Pipeline Execution Succeeded & Grounding Captured:** "
            "Automated RAGAS metric scoring requires external LLM-as-a-judge evaluation credentials. "
            "No mock scores were fabricated. You can inspect all retrieved context chunks, citations, "
            "and generated responses for each test case below.",
            icon="ℹ️",
        )
        if warning_msg:
            with st.expander("🔍 Engine Diagnostics", expanded=False):
                st.caption(f"**Details:** {warning_msg}")

    # ── 4 Top KPI Scorecards ────────────────────────────────────
    metric_keys = [
        ("faithfulness", "Faithfulness", "Hallucination-free (Target ≥ 0.85)"),
        ("answer_relevancy", "Answer Relevancy", "Query Alignment (Target ≥ 0.80)"),
        ("context_precision", "Context Precision", "Ranking Quality (Target ≥ 0.75)"),
        ("context_recall", "Context Recall", "Coverage (Target ≥ 0.80)"),
    ]

    cols = st.columns(4)
    has_valid_scores = False

    for col, (key, label, target_hint) in zip(cols, metric_keys):
        score_val = aggregate.get(key)
        with col:
            if isinstance(score_val, (int, float)):
                has_valid_scores = True
                badge_class = "good" if score_val >= 0.8 else ("medium" if score_val >= 0.5 else "poor")
                val_display = f"{score_val:.3f}"
            else:
                badge_class = "medium"
                val_display = "N/A"

            st.markdown(
                f"""
                <div class="ragas-kpi-card">
                    <div class="ragas-kpi-title">{label}</div>
                    <div class="ragas-kpi-val"><span class="score-badge {badge_class}">{val_display}</span></div>
                    <div class="ragas-kpi-target">{target_hint}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Visual Charts & Summary Table (if valid numeric scores exist) ───
    if has_valid_scores:
        col_radar, col_table = st.columns([1, 1])
        with col_radar:
            radar_dict = {
                label: float(aggregate.get(k, 0.0) or 0.0)
                for k, label, _ in metric_keys
            }
            fig_radar = _create_radar_chart(radar_dict, title="RAGAS Performance Polygon")
            st.plotly_chart(fig_radar, use_container_width=True)

        with col_table:
            st.markdown("##### Performance Summary")
            df_summary = format_results_dataframe(ragas_results)
            st.dataframe(df_summary, use_container_width=True, hide_index=True)
    else:
        st.markdown("##### Evaluation Summary Table")
        df_summary = format_results_dataframe(ragas_results)
        st.dataframe(df_summary, use_container_width=True, hide_index=True)

    # ── Per-Question Grounding & Answer Drilldown ────────────────
    st.markdown("##### 🔬 Case-by-Case Response & Context Drilldown")
    st.caption("Expand each question to inspect the generated answer against the ground truth and retrieved chunks.")

    for idx, item in enumerate(per_question, start=1):
        q_text = item.get("question", "")
        ans_text = item.get("answer", "")
        gt_text = item.get("ground_truth", "")
        contexts = item.get("contexts", [])

        with st.expander(f"Case #{idx}: {q_text[:75]}…", expanded=(idx == 1)):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**🤖 Generated Answer:**")
                st.info(ans_text if ans_text else "No answer generated.")
            with c2:
                st.markdown("**🎯 Reference Ground Truth:**")
                st.success(gt_text if gt_text else "No ground truth specified.")

            # Metric scores for this case if available
            case_scores = {
                label: item.get(k)
                for k, label, _ in metric_keys
                if isinstance(item.get(k), (int, float))
            }
            if case_scores:
                score_pills = " ".join([
                    f'<span class="score-badge {"good" if v >= 0.8 else "medium"}">{k}: {v:.2f}</span>'
                    for k, v in case_scores.items()
                ])
                st.markdown(f"**Scores:** {score_pills}", unsafe_allow_html=True)

            # Retrieved Contexts Inspector
            if contexts:
                with st.expander(f"📦 Inspect Retrieved Chunks ({len(contexts)})", expanded=False):
                    for c_idx, chunk_text in enumerate(contexts, start=1):
                        st.markdown(
                            f"""
                            <div class="chunk-viewer">
                                <div class="chunk-meta">
                                    <span>Chunk #{c_idx}</span>
                                    <span class="retriever-badge">Retrieved Context</span>
                                </div>
                                <div>{chunk_text}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

    # ── Export Results ──────────────────────────────────────────
    st.markdown("---")
    col_dl_json, col_dl_csv = st.columns(2)
    with col_dl_json:
        json_data = json.dumps(ragas_results, indent=2, default=str)
        st.download_button(
            "📥 Download Full Evaluation JSON",
            data=json_data,
            file_name=f"ragas_evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True,
        )
    with col_dl_csv:
        csv_data = df_summary.to_csv(index=False)
        st.download_button(
            "📊 Download Summary CSV",
            data=csv_data,
            file_name=f"ragas_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
        )


def _render_comparison_tab(settings: Dict[str, Any]) -> None:
    """Render the LLM vs RAG Comparison tab contents."""
    st.markdown("#### ⚔️ Direct LLM vs Hybrid RAG Comparison")
    st.caption(
        "Compare answers generated by the LLM alone versus the full Hybrid "
        "RAG pipeline. Evaluate which approach produces more accurate, "
        "faithful responses."
    )

    # Reuse the same eval data input
    eval_data = st.session_state.get("eval_data")
    if not eval_data:
        st.info(
            "ℹ️ Go to the **RAGAS Evaluation** tab first and load evaluation "
            "data (upload or samples)."
        )
        return

    st.caption(f"Using **{len(eval_data)}** evaluation questions.")

    if not st.button("⚔️ Run Comparison", type="primary", key="run_comparison"):
        if "comparison_results" in st.session_state:
            _display_comparison_results(st.session_state["comparison_results"])
        return

    # Pre-flight
    if not st.session_state.get("documents_processed"):
        st.warning("⚠️ Process documents first.")
        return
    api_key = settings.get("api_key", "")
    if not api_key:
        st.warning("⚠️ Set a Groq API key in the sidebar.")
        return

    progress = st.progress(0, text="Running comparison…")
    llm = get_groq_llm(model_name=settings["model_name"], api_key=api_key)
    hybrid_retriever = HybridRetriever(
        faiss_index=st.session_state["faiss_index"],
        keyword_retriever=st.session_state["keyword_retriever"],
    )
    top_k = settings.get("top_k", 5)

    comparison_items: List[Dict[str, Any]] = []
    total = len(eval_data)

    for i, item in enumerate(eval_data):
        progress.progress(
            int((i / total) * 80),
            text=f"Comparing question {i + 1}/{total}…",
        )
        question = item["question"]
        ground_truth = item["ground_truth"]

        try:
            # ── Direct LLM ──────────────────────────────────────
            direct_answer, direct_time = generate_direct_answer(question, llm)

            # ── Hybrid RAG ──────────────────────────────────────
            chunks, _ = hybrid_retriever.retrieve(question, top_k, top_k)
            context_docs = [c["document"] for c in chunks if c.get("document")]
            rag_answer, rag_time = generate_answer(question, context_docs, llm)

            comparison_items.append(
                {
                    "question": question,
                    "ground_truth": ground_truth,
                    "direct_answer": direct_answer,
                    "rag_answer": rag_answer,
                    "direct_time_ms": direct_time,
                    "rag_time_ms": rag_time,
                    "contexts": [d.page_content for d in context_docs],
                }
            )
        except Exception as exc:
            st.error(f"Error on Q{i + 1}: {exc}")

    # Run RAGAS on both sets
    progress.progress(85, text="Computing comparison metrics…")
    try:
        comparison_results = run_comparison(comparison_items)
    except Exception as exc:
        progress.empty()
        st.error(f"Comparison evaluation failed: {exc}")
        return

    progress.progress(100, text="✅ Comparison complete!")
    st.session_state["comparison_results"] = comparison_results
    _display_comparison_results(comparison_results)


def _display_comparison_results(results: Any) -> None:
    """Render comparison results with side-by-side answers and charts."""
    st.markdown("---")

    # Extract structured data
    if isinstance(results, dict):
        items = results.get("items", [])
        summary = results.get("summary", {})
    else:
        items = getattr(results, "items", [])
        summary = getattr(results, "summary", {})

    # ── Side-by-side answers ────────────────────────────────────
    st.markdown("##### 📝 Side-by-Side Answers")
    for idx, item in enumerate(items):
        question = item.get("question", f"Question {idx + 1}")
        with st.expander(f"Q{idx + 1}: {question[:80]}…", expanded=(idx == 0)):
            col_direct, col_rag = st.columns(2)
            with col_direct:
                st.markdown(
                    f'<div class="comparison-answer-card">'
                    f"<h4>🤖 Direct LLM</h4>"
                    f"{item.get('direct_answer', 'N/A')}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with col_rag:
                st.markdown(
                    f'<div class="comparison-answer-card">'
                    f"<h4>🧠 Hybrid RAG</h4>"
                    f"{item.get('rag_answer', 'N/A')}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    # ── Grouped bar chart of RAGAS metrics ──────────────────────
    if isinstance(summary, dict) and summary:
        st.markdown("##### 📊 Metric Comparison")
        metric_names = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        chart_data: Dict[str, list] = {"Metric": [], "Direct LLM": [], "Hybrid RAG": []}

        direct_metrics = summary.get("direct_llm", {})
        rag_metrics = summary.get("hybrid_rag", {})

        for m in metric_names:
            chart_data["Metric"].append(m.replace("_", " ").title())
            chart_data["Direct LLM"].append(
                direct_metrics.get(m, 0) if isinstance(direct_metrics, dict) else 0
            )
            chart_data["Hybrid RAG"].append(
                rag_metrics.get(m, 0) if isinstance(rag_metrics, dict) else 0
            )

        df_chart = pd.DataFrame(chart_data)
        fig_grouped = _create_grouped_bar_chart(
            df_chart, title="Direct LLM vs Hybrid RAG – RAGAS Metrics"
        )
        st.plotly_chart(fig_grouped, use_container_width=True)

        # ── Radar overlay ───────────────────────────────────────
        fig_overlay = go.Figure()

        direct_vals = [direct_metrics.get(m, 0) for m in metric_names]
        rag_vals = [rag_metrics.get(m, 0) for m in metric_names]
        theta_labels = [m.replace("_", " ").title() for m in metric_names]

        # Close polygons
        direct_vals.append(direct_vals[0])
        rag_vals.append(rag_vals[0])
        theta_labels_closed = theta_labels + [theta_labels[0]]

        fig_overlay.add_trace(
            go.Scatterpolar(
                r=direct_vals,
                theta=theta_labels_closed,
                fill="toself",
                fillcolor="rgba(248,113,113,0.12)",
                line=dict(color="rgba(248,113,113,0.7)", width=2),
                name="Direct LLM",
            )
        )
        fig_overlay.add_trace(
            go.Scatterpolar(
                r=rag_vals,
                theta=theta_labels_closed,
                fill="toself",
                fillcolor="rgba(108,99,255,0.12)",
                line=dict(color="rgba(108,99,255,0.7)", width=2),
                name="Hybrid RAG",
            )
        )

        fig_overlay.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(
                    visible=True,
                    range=[0, 1],
                    gridcolor="rgba(108,99,255,0.1)",
                ),
                angularaxis=dict(gridcolor="rgba(108,99,255,0.1)"),
            ),
            showlegend=True,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#FAFAFA"),
            title=dict(text="Radar Overlay – LLM vs RAG", font=dict(size=14)),
            margin=dict(l=60, r=60, t=60, b=40),
            height=400,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
            ),
        )
        st.plotly_chart(fig_overlay, use_container_width=True)

        # ── Summary table with improvement % ────────────────────
        st.markdown("##### 📋 Improvement Summary")
        summary_rows: List[Dict[str, Any]] = []
        for m in metric_names:
            d_val = direct_metrics.get(m, 0) if isinstance(direct_metrics, dict) else 0
            r_val = rag_metrics.get(m, 0) if isinstance(rag_metrics, dict) else 0
            improvement = ((r_val - d_val) / d_val * 100) if d_val != 0 else 0
            summary_rows.append(
                {
                    "Metric": m.replace("_", " ").title(),
                    "Direct LLM": f"{d_val:.3f}",
                    "Hybrid RAG": f"{r_val:.3f}",
                    "Improvement": f"{improvement:+.1f}%",
                }
            )
        st.dataframe(
            pd.DataFrame(summary_rows),
            use_container_width=True,
            hide_index=True,
        )


def _display_benchmark_results(benchmark_output: Dict[str, Any]) -> None:
    """Render comprehensive benchmark visualizations, comparison tables, and case drills."""
    summary = benchmark_output.get("summary", {})
    results = benchmark_output.get("results", [])
    total_cases = benchmark_output.get("total_test_cases", 0)
    top_k = benchmark_output.get("top_k", 5)

    st.markdown("---")
    st.markdown("### 📊 Benchmark Summary")
    st.caption(f"Evaluated **{total_cases}** test cases with **top_k = {top_k}** across all 4 retrieval strategies.")

    # ── Top-level stat cards ─────────────────────────────────────
    col_v, col_b, col_p, col_h = st.columns(4)
    strat_cols = {
        "vector": (col_v, "🟢 1. Vector (FAISS)", "#4ade80"),
        "bm25": (col_b, "🔵 2. BM25 (Keyword)", "#38bdf8"),
        "pageindex": (col_p, "🟡 3. PageIndex (Structure)", "#fbbf24"),
        "hybrid": (col_h, "🟣 4. Hybrid (Dense+Sparse)", "#a78bfa"),
    }

    for strat_key, (col, label, color) in strat_cols.items():
        stats = summary.get(strat_key, {})
        avg_time = stats.get("avg_retrieval_time_ms", 0.0)
        avg_chunks = stats.get("avg_chunks_retrieved", 0.0)
        overlap = stats.get("avg_ground_truth_overlap", 0.0)
        errors = stats.get("error_count", 0)

        with col:
            st.markdown(
                f"""
                <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-left: 4px solid {color}; border-radius: 8px; padding: 0.8rem; margin-bottom: 0.8rem;">
                    <strong style="color: {color}; font-size: 0.85rem;">{label}</strong>
                    <div style="font-size: 1.4rem; font-weight: 700; margin-top: 0.3rem;">{avg_time:.1f} <span style="font-size: 0.75rem; font-weight: normal; color: #888;">ms</span></div>
                    <div style="font-size: 0.75rem; color: #aaa; margin-top: 0.2rem;">
                        📦 Avg Chunks: <b>{avg_chunks:.1f}</b><br>
                        🎯 GT Overlap: <b>{overlap:.1%}</b><br>
                        {'⚠️ Errors: <span style="color:#f87171;">' + str(errors) + '</span>' if errors > 0 else '✅ 0 Errors'}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── Comparison DataFrame Table ──────────────────────────────
    st.markdown("##### 📋 Side-by-Side Comparison Matrix")
    summary_df = FourWayBenchmarkRunner.format_summary_dataframe(benchmark_output)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # ── Visual Plotly Charts ─────────────────────────────────────
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.markdown("##### ⏱️ Retrieval Latency Comparison")
        latencies = [summary.get(k, {}).get("avg_retrieval_time_ms", 0.0) for k in ["vector", "bm25", "pageindex", "hybrid"]]
        strat_names = ["Vector", "BM25", "PageIndex", "Hybrid"]
        colors = ["#4ade80", "#38bdf8", "#fbbf24", "#a78bfa"]

        fig_lat = go.Figure(
            data=[go.Bar(x=strat_names, y=latencies, marker_color=colors, text=[f"{val:.1f} ms" for val in latencies], textposition="auto")]
        )
        fig_lat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#FAFAFA"),
            yaxis=dict(title="Milliseconds (ms)", gridcolor="rgba(108,99,255,0.08)"),
            margin=dict(l=40, r=20, t=30, b=30),
            height=300,
        )
        st.plotly_chart(fig_lat, use_container_width=True)

    with col_chart2:
        st.markdown("##### 🎯 Ground Truth Lexical Overlap")
        overlaps = [summary.get(k, {}).get("avg_ground_truth_overlap", 0.0) * 100 for k in ["vector", "bm25", "pageindex", "hybrid"]]
        fig_ov = go.Figure(
            data=[go.Bar(x=strat_names, y=overlaps, marker_color=colors, text=[f"{val:.1f}%" for val in overlaps], textposition="auto")]
        )
        fig_ov.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#FAFAFA"),
            yaxis=dict(title="Overlap (%)", range=[0, 100], gridcolor="rgba(108,99,255,0.08)"),
            margin=dict(l=40, r=20, t=30, b=30),
            height=300,
        )
        st.plotly_chart(fig_ov, use_container_width=True)

    # ── Per-Case Detailed Inspection ─────────────────────────────
    st.markdown("##### 🔍 Test Case Breakdown")
    for case in results:
        case_id = case.get("case_id", 1)
        q_text = case.get("question", "")
        gt_text = case.get("ground_truth", "")

        with st.expander(f"Case {case_id}: {q_text[:85]}…", expanded=False):
            if gt_text:
                st.caption(f"**Ground Truth Reference:** {gt_text}")

            t_vec, t_bm, t_pg, t_hyb = st.tabs(["🟢 Vector", "🔵 BM25", "🟡 PageIndex", "🟣 Hybrid"])
            tabs_map = {
                "vector": t_vec,
                "bm25": t_bm,
                "pageindex": t_pg,
                "hybrid": t_hyb,
            }

            for s_key, tab in tabs_map.items():
                s_data = case["strategies"].get(s_key, {})
                with tab:
                    if s_data.get("error"):
                        st.error(f"❌ Error: {s_data['error']}")
                    else:
                        st.markdown(
                            f"**Latency:** `{s_data.get('retrieval_time_ms', 0)} ms` &nbsp;|&nbsp; "
                            f"**Chunks:** `{s_data.get('num_chunks', 0)}` &nbsp;|&nbsp; "
                            f"**GT Overlap:** `{s_data.get('ground_truth_overlap', 0):.1%}`"
                        )
                        if s_data.get("sources"):
                            st.caption(f"**Sources:** {', '.join(s_data['sources'])}")

                        # Answer if generated
                        if s_data.get("answer"):
                            st.markdown(f"**Generated Answer:**\n\n{s_data['answer']}")

                        # Snippets
                        snippets = s_data.get("chunks_preview", [])
                        if snippets:
                            st.markdown("**Top Retrieved Chunks:**")
                            for idx_snip, snip in enumerate(snippets, start=1):
                                st.markdown(
                                    f"> **{idx_snip}.** {snip['text']} "
                                    f"*(Source: `{snip.get('source', 'N/A')}`, Score: `{snip.get('score', 0):.3f}`)*"
                                )

    # ── Export JSON Button ──────────────────────────────────────
    st.markdown("---")
    col_dl, _ = st.columns([1, 2])
    with col_dl:
        json_output = json.dumps(benchmark_output, indent=2)
        st.download_button(
            label="📥 Download Full Benchmark JSON",
            data=json_output,
            file_name=f"ragnexus_benchmark_4way_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True,
        )


def _render_benchmark_tab(settings: Dict[str, Any]) -> None:
    """Render the 4-Way Retrieval Benchmark tab."""
    st.markdown("#### 🏆 4-Way Retrieval Benchmark (Vector vs BM25 vs PageIndex vs Hybrid)")
    st.caption(
        "Execute a standardized, empirical comparison across all four retrieval strategies "
        "on identical queries. Compare latency, chunk counts, source precision, and lexical grounding "
        "without simulated metrics."
    )

    col_upload, col_sample = st.columns([3, 1])
    bench_data: Optional[List[Dict[str, str]]] = None

    with col_upload:
        uploaded_bench = st.file_uploader(
            "Upload benchmark test cases (JSON)",
            type=["json"],
            key="benchmark_upload",
            help='Format: [{"question": "...", "ground_truth": "..."}]',
        )
        if uploaded_bench:
            try:
                bench_data = json.load(uploaded_bench)
                st.success(f"Loaded **{len(bench_data)}** test cases.")
            except Exception as exc:
                st.error(f"Invalid JSON: {exc}")

    with col_sample:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("📋 Use Default Suite", use_container_width=True, key="btn_use_default_bench"):
            bench_data = DEFAULT_BENCHMARK_CASES
            st.info(f"Using **{len(DEFAULT_BENCHMARK_CASES)}** default benchmark questions.")

    if bench_data is not None:
        st.session_state["benchmark_data"] = bench_data
    bench_data = st.session_state.get("benchmark_data")

    if not bench_data:
        st.info("💡 Upload a JSON test set or click **'Use Default Suite'** to begin.")
        if "benchmark_output" in st.session_state:
            _display_benchmark_results(st.session_state["benchmark_output"])
        return

    with st.expander("👀 Preview Benchmark Test Cases", expanded=False):
        st.dataframe(pd.DataFrame(bench_data), use_container_width=True, hide_index=True)

    # ── Benchmark execution options ──────────────────────────────
    col_opt1, col_opt2 = st.columns([1, 1])
    with col_opt1:
        gen_answers = st.checkbox(
            "Generate LLM Answers for each strategy",
            value=False,
            help="Condition LLM generation on retrieved chunks for each strategy. Requires Groq API key and increases execution time.",
        )

    # Pre-flight check before execution
    if not st.session_state.get("documents_processed"):
        st.warning("⚠️ Please upload and process documents in the sidebar first before running the benchmark.")
        return

    if st.button("🚀 Run 4-Way Benchmark", type="primary", key="btn_run_benchmark"):
        api_key = settings.get("api_key", "")
        llm = None
        if gen_answers:
            if not api_key:
                st.error("🔑 Groq API key is required to generate answers. Please enter it in the sidebar.")
                return
            llm = get_groq_llm(model_name=settings["model_name"], api_key=api_key)

        hybrid_retriever = None
        if st.session_state.get("faiss_index") and st.session_state.get("keyword_retriever"):
            hybrid_retriever = HybridRetriever(
                faiss_index=st.session_state["faiss_index"],
                keyword_retriever=st.session_state["keyword_retriever"],
            )

        runner = FourWayBenchmarkRunner(
            semantic_retriever=st.session_state.get("faiss_index"),
            keyword_retriever=st.session_state.get("keyword_retriever"),
            pageindex_retriever=st.session_state.get("pageindex_retriever"),
            hybrid_retriever=hybrid_retriever,
            llm=llm,
            top_k=settings.get("top_k", 5),
        )

        with st.spinner("Running 4-Way Retrieval Benchmark across all test cases..."):
            try:
                benchmark_output = runner.run_benchmark(bench_data, generate_answers=gen_answers)
                report_path = runner.save_benchmark_report(benchmark_output)
                st.session_state["benchmark_output"] = benchmark_output
                st.success(f"✅ Benchmark completed successfully! Report saved to `{report_path}`.")
            except Exception as exc:
                st.error(f"Benchmark failed: {exc}")
                return

    if "benchmark_output" in st.session_state:
        _display_benchmark_results(st.session_state["benchmark_output"])


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def render_evaluation_dashboard(settings: Dict[str, Any]) -> None:
    """
    Render the full evaluation dashboard with RAGAS, comparison, and 4-way benchmark tabs.

    Args:
        settings: Dict returned by ``sidebar.render_sidebar()``.
    """
    st.markdown(EVAL_CSS, unsafe_allow_html=True)

    tab_ragas, tab_compare, tab_bench = st.tabs(
        ["📊 RAGAS Evaluation", "⚔️ LLM vs RAG Comparison", "🏆 4-Way Retrieval Benchmark"]
    )

    with tab_ragas:
        _render_ragas_tab(settings)

    with tab_compare:
        _render_comparison_tab(settings)

    with tab_bench:
        _render_benchmark_tab(settings)
