"""
Streamlit UI — Agentic AI Product Recommendation & Review Analysis System
Sections:
  1. Analysis & Optimization (main pipeline + visualizations)
  2. Review Management (text + file upload)
  3. Assistant Chatbot (RAG chat)
"""
import streamlit as st
import requests
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os

# For cloud deployment, use the Render backend; for local development, use localhost.
# For cloud deployment, use the internal Render URL if available; otherwise use the public one.
# Note: Streamlit runs on the server, so we can use internal networking (http://service-name:port)
RENDER_API_URL = "http://prompt-optimization-backend:8085"
API_URL = os.getenv("API_URL", RENDER_API_URL if os.getenv("RENDER") else "http://localhost:8085")

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Agentic Product Advisor",
    layout="wide",
    page_icon="🤖",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .main { background: #0a0e1a; }
  section[data-testid="stSidebar"] { background: #0f1629; border-right: 1px solid #1e2d4a; }

  /* Metric cards */
  .metric-card {
    background: linear-gradient(135deg, #1a2240 0%, #0f1629 100%);
    border: 1px solid #2a3a5c;
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 10px;
  }
  .metric-label { color: #8899bb; font-size: 12px; font-weight: 500; text-transform: uppercase; letter-spacing: 0.8px; }
  .metric-value { color: #e0eaff; font-size: 28px; font-weight: 700; }
  .metric-sub { color: #4a90d9; font-size: 12px; }

  /* Agent pipeline badges */
  .agent-pipeline {
    display: flex; align-items: center; gap: 0; flex-wrap: wrap;
    background: #0f1629; border: 1px solid #1e2d4a;
    border-radius: 10px; padding: 12px 16px; margin: 12px 0;
  }
  .agent-badge {
    background: linear-gradient(135deg, #1a3a6c, #0f2244);
    border: 1px solid #2a5098; color: #7cb8ff;
    border-radius: 6px; padding: 6px 14px;
    font-size: 13px; font-weight: 600; white-space: nowrap;
  }
  .agent-arrow { color: #3a6aa8; font-size: 18px; font-weight: 700; padding: 0 6px; }

  /* Technique badges */
  .technique-badge {
    display: inline-block;
    background: linear-gradient(90deg, #1a3a6c, #162d5a);
    border: 1px solid #2a5098; color: #7cb8ff;
    border-radius: 4px; padding: 2px 8px;
    font-size: 11px; font-weight: 600; margin-right: 4px; margin-bottom: 4px;
  }

  /* Score bar */
  .score-row { display: flex; align-items: center; margin-bottom: 6px; gap: 10px; }
  .score-label { color: #8899bb; font-size: 12px; width: 110px; flex-shrink: 0; }
  .score-bar-bg { flex: 1; background: #1a2240; border-radius: 4px; height: 8px; }
  .score-bar-fill { height: 8px; border-radius: 4px; background: linear-gradient(90deg, #1e5aba, #4a90d9); }
  .score-pct { color: #e0eaff; font-size: 12px; font-weight: 600; width: 36px; text-align: right; }

  /* Section headers */
  .section-header {
    color: #e0eaff; font-size: 18px; font-weight: 700;
    border-left: 3px solid #4a90d9; padding-left: 12px;
    margin: 18px 0 12px;
  }
  .sub-header { color: #7cb8ff; font-size: 14px; font-weight: 600; margin: 10px 0 6px; }
  .info-chip {
    display: inline-block; background: #1a2240; border: 1px solid #2a3a5c;
    color: #8899bb; border-radius: 20px; padding: 3px 10px;
    font-size: 11px; margin: 2px;
  }

  /* Chat bubbles */
  .chat-user { background: #1a3a6c; border-radius: 12px 12px 4px 12px; padding: 10px 14px; margin: 6px 0; color: #e0eaff; }
  .chat-bot { background: #0f2244; border-radius: 12px 12px 12px 4px; padding: 10px 14px; margin: 6px 0; color: #c0d8ff; border-left: 3px solid #4a90d9; }

  /* Verdict highlight */
  .verdict-box {
    background: linear-gradient(135deg, #0f2040, #162d5a);
    border: 1px solid #4a90d9; border-radius: 10px;
    padding: 14px 18px; margin: 10px 0;
  }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 Product Advisor")
    st.markdown("---")

    # Health check + model info
    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()
        st.success("✅ Backend Connected")
        # Review count
        rev_data = requests.get(f"{API_URL}/get-reviews", timeout=3).json()
        st.info(f"📦 Reviews in DB: **{rev_data.get('total_reviews', 0)}**")
    except Exception:
        st.error("⚠️ Backend Offline — start FastAPI first")

    st.markdown("---")
    st.markdown("### ⚙️ Model Settings")
    available_models = [
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
        "llama3-70b-8192",
        "llama3-8b-8192",
        "mixtral-8x7b-32768",
        "gemma2-9b-it",
    ]
    selected_model = st.selectbox("LLM Model (Groq)", available_models, index=0)
    max_iters = st.slider("Optimization Iterations", 1, 5, 3)
    n_reviews = st.slider("Reviews to Retrieve (RAG)", 1, 10, 5)

    st.markdown("---")
    st.markdown("### 🔬 Prompt Techniques")
    techniques = [
        "🎭 Role Prompting",
        "📋 Structured Output",
        "🔗 Chain-of-Thought",
        "⚡ Few-shot Examples",
        "🚧 Constraint-based",
        "🔄 Prompt Comparison",
        "🔁 Iterative Refinement",
    ]
    for t in techniques:
        st.markdown(f"<span class='info-chip'>{t}</span>", unsafe_allow_html=True)

# ── Main Header ────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 10px 0 18px'>
  <h1 style='color:#e0eaff; font-size:2.1em; font-weight:800; margin:0'>
    🤖 Agentic AI Product Recommendation System
  </h1>
  <p style='color:#7cb8ff; font-size:15px; margin:6px 0 0'>
    RAG Pipeline · Multi-Agent Orchestration · Advanced Prompt Engineering · Groq LLM
  </p>
</div>
""", unsafe_allow_html=True)

# Agent workflow diagram
st.markdown("""
<div class='agent-pipeline'>
  <span class='agent-badge'>🔍 Retrieval Agent</span>
  <span class='agent-arrow'>→</span>
  <span class='agent-badge'>✍️ Prompt Generator</span>
  <span class='agent-arrow'>→</span>
  <span class='agent-badge'>⚡ Execution Agent</span>
  <span class='agent-arrow'>→</span>
  <span class='agent-badge'>📊 Evaluation Agent</span>
  <span class='agent-arrow'>→</span>
  <span class='agent-badge'>🔁 Optimization Agent</span>
</div>
""", unsafe_allow_html=True)

# ── Tabs ───────────────────────────────────────────────────────────────────────
tabs = st.tabs(["🚀 Analysis & Optimization", "📂 Review Management", "💬 Assistant Chatbot"])

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1: Analysis & Optimization
# ══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    col_input, col_output = st.columns([1, 1.4])

    with col_input:
        st.markdown("<div class='section-header'>🎯 Query Configuration</div>", unsafe_allow_html=True)
        product_query = st.text_area(
            "Product / Feature Query",
            placeholder="e.g.\n• Best features of iPhone 15 Pro\n• Review summary for Sony WH-1000XM5\n• Should I buy the Samsung Galaxy S24?",
            height=110,
            key="product_query_input",
        )
        extra_context = st.text_area(
            "Additional Context (optional)",
            placeholder="Paste extra reviews or notes here…",
            height=60,
        )

        run_btn = st.button(
            "🚀 Run Agentic Optimization Loop",
            type="primary",
            use_container_width=True,
        )

        if run_btn:
            if not product_query.strip():
                st.warning("⚠️ Please enter a product query.")
            else:
                with st.status(
                    "🕵️ Agents working: Retrieval → Generation → Execution → Evaluation → Optimization…",
                    expanded=True,
                ) as status:
                    try:
                        st.write("🔍 **Retrieval Agent** — fetching relevant reviews from vector DB…")
                        st.write("✍️ **Prompt Generator** — creating 4 prompt variations with all 7 techniques…")
                        payload = {
                            "task": product_query.strip(),
                            "input_data": extra_context.strip(),
                            "max_iterations": max_iters,
                            "model_name": selected_model,
                        }
                        resp = requests.post(
                            f"{API_URL}/optimize-prompt", json=payload, timeout=600
                        )
                        if resp.status_code == 200:
                            st.write("⚡ **Execution Agent** — LLM responses collected.")
                            st.write("📊 **Evaluation Agent** — scoring Relevance·Completeness·Clarity·Structure…")
                            st.write("🔁 **Optimization Agent** — iterative refinement complete.")
                            st.session_state["opt_results"] = resp.json()
                            status.update(label="✅ Optimization Complete!", state="complete")
                        else:
                            status.update(label="❌ Error from Backend", state="error")
                            st.error(f"Backend error: {resp.text}")
                    except Exception as e:
                        status.update(label="❌ Connection Error", state="error")
                        st.error(f"Cannot reach backend: {e}")

    # ── Results Panel ──────────────────────────────────────────────────────────
    with col_output:
        if "opt_results" in st.session_state:
            res = st.session_state["opt_results"]

            # ── Top metrics ─────────────────────────────────────────────────────
            st.markdown("<div class='section-header'>📊 Optimization Dashboard</div>", unsafe_allow_html=True)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("🏆 Best Score", f"{res['score']:.1f}/10")
            m2.metric("🔄 Iterations", res["iterations"])
            m3.metric("📄 Reviews Used", len(res.get("retrieved_reviews", [])))
            m4.metric("🪙 Tokens Used", f"{res.get('total_tokens', 0):,}")

            # ── Product Detection Badge ─────────────────────────────────────────
            det_prod = res.get("detected_product")
            if det_prod:
                st.info(f"🎯 **Detected Product Context:** `{det_prod}` — Retrieved reviews specifically for this product.")
            else:
                st.warning("⚠️ **No specific product detected in query.** Defaulting to general review retrieval across all products.")

            # ── Retrieved context ───────────────────────────────────────────────
            if res.get("retrieved_keywords"):
                st.markdown("<div class='sub-header'>🔑 Extracted Keywords from Reviews</div>", unsafe_allow_html=True)
                kw_html = " ".join(f"<span class='info-chip'>{k}</span>" for k in res["retrieved_keywords"])
                st.markdown(kw_html, unsafe_allow_html=True)

            # ── Final answer ────────────────────────────────────────────────────
            st.markdown("<div class='verdict-box'><b style='color:#7cb8ff'>📝 Final Optimized Answer</b></div>", unsafe_allow_html=True)
            st.markdown(res.get("response", "_No response generated._"))

            # ── Improvement trend chart ─────────────────────────────────────────
            improvements = res.get("improvements", [])
            if len(improvements) > 1:
                st.markdown("<div class='sub-header'>📈 Score Improvement Trend</div>", unsafe_allow_html=True)
                trend_df = pd.DataFrame({
                    "Iteration": list(range(1, len(improvements) + 1)),
                    "Score": improvements,
                })
                fig = px.line(
                    trend_df, x="Iteration", y="Score", markers=True,
                    title="Prompt Score Across Iterations",
                    color_discrete_sequence=["#4a90d9"],
                )
                fig.update_layout(
                    plot_bgcolor="#0f1629", paper_bgcolor="#0a0e1a",
                    font_color="#8899bb", xaxis_showgrid=False,
                    yaxis_range=[0, 10],
                    title_font_color="#e0eaff",
                )
                fig.update_traces(line_width=2.5, marker_size=8)
                st.plotly_chart(fig, use_container_width=True)

    # ── Prompt Variations (iteration-wise) ─────────────────────────────────────
    if "opt_results" in st.session_state:
        res = st.session_state["opt_results"]
        experiments = res.get("experiments", [])

        if experiments:
            st.markdown("---")
            st.markdown("<div class='section-header'>🔬 Prompt Variations & Evaluation Results</div>", unsafe_allow_html=True)

            # Group by iteration
            by_iter: dict = {}
            for exp in experiments:
                it = exp.get("iteration", 1)
                by_iter.setdefault(it, []).append(exp)

            for it_num in sorted(by_iter.keys()):
                st.markdown(f"#### Iteration {it_num}")
                iter_exps = by_iter[it_num]

                for idx, exp in enumerate(iter_exps):
                    technique = exp.get("technique", f"Variation {idx+1}")
                    score = exp.get("score", 0)
                    metrics = exp.get("metrics", {})
                    conf = exp.get("confidence", 0.8)

                    with st.expander(
                        f"{'🥇' if score == max(e['score'] for e in experiments) else '📄'} "
                        f"**{technique}** — Score: {score:.1f}/10  |  Confidence: {conf:.0%}",
                        expanded=(idx == 0 and it_num == 1),
                    ):
                        ec1, ec2 = st.columns([1.2, 1])
                        with ec1:
                            st.markdown("<div class='sub-header'>📌 Prompt Used</div>", unsafe_allow_html=True)
                            st.code(exp.get("prompt", "")[:1500], language="markdown")

                            st.markdown("<div class='sub-header'>💬 LLM Response</div>", unsafe_allow_html=True)
                            st.markdown(exp.get("response", "_No response_"))

                        with ec2:
                            st.markdown("<div class='sub-header'>📊 Score Breakdown</div>", unsafe_allow_html=True)
                            score_items = [
                                ("Relevance", metrics.get("relevance", 0), "40%"),
                                ("Completeness", metrics.get("completeness", 0), "30%"),
                                ("Clarity", metrics.get("clarity", 0), "20%"),
                                ("Structure", metrics.get("structure", 0), "10%"),
                            ]
                            for label, val, weight in score_items:
                                pct = int(val / 10 * 100)
                                st.markdown(
                                    f"""<div class='score-row'>
                                      <span class='score-label'>{label} ({weight})</span>
                                      <div class='score-bar-bg'><div class='score-bar-fill' style='width:{pct}%'></div></div>
                                      <span class='score-pct'>{val:.1f}</span>
                                    </div>""",
                                    unsafe_allow_html=True,
                                )

                            # Radar chart for score breakdown
                            radar_labels = ["Relevance", "Completeness", "Clarity", "Structure"]
                            radar_vals = [
                                metrics.get("relevance", 0),
                                metrics.get("completeness", 0),
                                metrics.get("clarity", 0),
                                metrics.get("structure", 0),
                            ]
                            fig_radar = go.Figure(go.Scatterpolar(
                                r=radar_vals + [radar_vals[0]],
                                theta=radar_labels + [radar_labels[0]],
                                fill="toself",
                                fillcolor="rgba(74,144,217,0.15)",
                                line=dict(color="#4a90d9", width=2),
                            ))
                            fig_radar.update_layout(
                                polar=dict(
                                    radialaxis=dict(range=[0, 10], showticklabels=True, color="#8899bb"),
                                    bgcolor="#0f1629",
                                ),
                                paper_bgcolor="#0a0e1a",
                                showlegend=False,
                                height=240,
                                margin=dict(l=30, r=30, t=20, b=20),
                            )
                            st.plotly_chart(fig_radar, use_container_width=True, key=f"radar_chart_{it_num}_{idx}")

                            st.markdown("<div class='sub-header'>🧠 Evaluator Reasoning</div>", unsafe_allow_html=True)
                            st.caption(exp.get("reasoning", "N/A"))
                            st.markdown(f"⏱️ `{exp.get('execution_time', 0):.2f}s` · 🤖 `{exp.get('model_name', 'N/A')}`")

        # ── Best Prompt ─────────────────────────────────────────────────────────
        if res.get("best_prompt"):
            st.markdown("---")
            st.markdown("<div class='section-header'>🏆 Final Best Prompt (After Refinement)</div>", unsafe_allow_html=True)
            st.code(res["best_prompt"], language="markdown")
            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.download_button(
                    "⬇️ Download Best Prompt",
                    data=res["best_prompt"],
                    file_name="best_prompt.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            with col_dl2:
                export_json = json.dumps(res, indent=2)
                st.download_button(
                    "⬇️ Download Full Report (JSON)",
                    data=export_json,
                    file_name=f"product_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True,
                )

        # ── Few-shot examples panel ─────────────────────────────────────────────
        st.markdown("---")
        with st.expander("📚 Few-Shot Examples Used in Prompts", expanded=False):
            st.markdown("""
**Example 1:**
> Review: *'Battery life is excellent but price is high'*
- **Pros:** Long battery life
- **Cons:** Expensive

**Example 2:**
> Review: *'Very lightweight and comfortable to use'*
- **Pros:** Lightweight, comfortable
- **Cons:** None

**Example 3:**
> Review: *'Great camera quality but heating issues after long use'*
- **Pros:** Excellent camera
- **Cons:** Overheating during extended use
""")

        with st.expander("🔗 Chain-of-Thought Reasoning Steps", expanded=False):
            st.markdown("""
The Chain-of-Thought prompts instruct the model to:
1. **Identify** key features mentioned in reviews
2. **Extract** pros (positive aspects)
3. **Extract** cons (negative aspects)
4. **Analyze** overall sentiment
5. **Decide** if the product is worth buying with justification
""")

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2: Review Management
# ══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown("<div class='section-header'>📥 Upload Product Reviews</div>", unsafe_allow_html=True)

    # Review count display
    try:
        rev_data = requests.get(f"{API_URL}/get-reviews", timeout=3).json()
        total_reviews = rev_data.get("total_reviews", 0)
        st.info(f"📦 **{total_reviews}** reviews currently stored in the vector database.")
    except Exception:
        st.warning("Could not fetch review count — check if backend is running.")

    rc1, rc2 = st.columns(2)
    with rc1:
        pid = st.text_input("Product Identifier", value="product_1", key="product_id_input")
    with rc2:
        upload_type = st.radio("Upload Method", ["✍️ Text Input", "📁 File Upload (JSON / TXT)"], horizontal=True)

    st.markdown("---")

    if "✍️ Text Input" in upload_type:
        reviews_text = st.text_area(
            "Paste reviews (one per line)",
            height=200,
            placeholder="The battery lasts all day — very impressed!\nCamera quality is superb, best I've used.\nA bit too expensive for what it offers.",
        )
        if st.button("⬆️ Upload Reviews", type="primary", use_container_width=True):
            reviews_list = [r.strip() for r in reviews_text.splitlines() if r.strip()]
            if not reviews_list:
                st.warning("No reviews detected — please enter at least one line.")
            else:
                with st.spinner("Uploading…"):
                    try:
                        resp = requests.post(
                            f"{API_URL}/upload-reviews",
                            json={"product_id": pid, "reviews": reviews_list},
                        )
                        if resp.status_code == 200:
                            data = resp.json()
                            st.success(f"✅ {data['message']}  |  DB total: {data.get('total_reviews', '?')}")
                        else:
                            st.error(f"Upload failed: {resp.text}")
                    except Exception as e:
                        st.error(f"Connection error: {e}")

    else:  # File upload
        uploaded_file = st.file_uploader(
            "Choose a TXT or JSON file",
            type=["txt", "json"],
            help="TXT: one review per line · JSON: list of strings or {'reviews': [...]}",
        )
        if uploaded_file and st.button("⬆️ Process & Upload File", type="primary", use_container_width=True):
            with st.spinner("Processing file…"):
                try:
                    import io
                    resp = requests.post(
                        f"{API_URL}/upload-file",
                        data={"product_id": pid},
                        files={"file": (uploaded_file.name, uploaded_file.getvalue(), "text/plain")},
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        st.success(f"✅ {data['message']}  |  DB total: {data.get('total_reviews', '?')}")
                    else:
                        st.error(f"Upload failed: {resp.text}")
                except Exception as e:
                    st.error(f"Connection error: {e}")

    st.markdown("---")
    with st.expander("⚠️ Danger Zone — Clear All Reviews"):
        st.warning("This will permanently delete all stored reviews from the vector database.")
        if st.button("🗑️ Clear All Reviews", type="secondary"):
            try:
                resp = requests.delete(f"{API_URL}/clear-reviews")
                if resp.status_code == 200:
                    st.success("All reviews cleared.")
                else:
                    st.error(resp.text)
            except Exception as e:
                st.error(f"Connection error: {e}")

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3: Assistant Chatbot
# ══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown("<div class='section-header'>💬 AI Product Assistant (RAG Chat)</div>", unsafe_allow_html=True)
    st.caption("Ask questions about stored products. The assistant retrieves relevant reviews and answers using the Groq LLM.")

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    # Display chat history
    chat_container = st.container()
    with chat_container:
        for turn in st.session_state["chat_history"]:
            role = turn["role"]
            content = turn["content"]
            if role == "user":
                with st.chat_message("user", avatar="👤"):
                    st.markdown(content)
            else:
                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown(content)
                    if turn.get("meta"):
                        m = turn["meta"]
                        st.caption(
                            f"📄 Reviews used: **{m.get('reviews_used', 0)}** · "
                            f"🧩 Product: {m.get('detected_product') or 'All'} · "
                            f"⏱️ {m.get('execution_time', 0):.2f}s · "
                            f"🔑 Keywords: {', '.join(m.get('keywords', [])[:5])}"
                        )

    # Chat input
    if query := st.chat_input("Ask about a product… e.g. 'Is the battery life good?'"):
        st.session_state["chat_history"].append({"role": "user", "content": query})
        with st.chat_message("user", avatar="👤"):
            st.markdown(query)

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("🔍 Retrieving relevant reviews…"):
                try:
                    history_payload = [
                        {"role": t["role"], "content": t["content"]}
                        for t in st.session_state["chat_history"][:-1]
                    ]
                    resp = requests.post(
                        f"{API_URL}/chat",
                        json={
                            "query": query,
                            "history": history_payload,
                            "model_name": selected_model,
                        },
                        timeout=60,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        answer = data["response"]
                        st.markdown(answer)
                        meta = {
                            "reviews_used": data.get("reviews_used", 0),
                            "keywords": data.get("keywords", []),
                            "execution_time": data.get("execution_time", 0),
                            "detected_product": data.get("detected_product"),
                        }
                        st.caption(
                            f"📄 Reviews used: **{meta['reviews_used']}** · "
                            f"🧩 Product: {meta.get('detected_product') or 'All'} · "
                            f"⏱️ {meta['execution_time']:.2f}s · "
                            f"🔑 Keywords: {', '.join(meta['keywords'][:5]) or 'N/A'}"
                        )
                        st.session_state["chat_history"].append({
                            "role": "assistant",
                            "content": answer,
                            "meta": meta,
                        })
                    else:
                        err_msg = f"Backend error: {resp.text}"
                        st.error(err_msg)
                        st.session_state["chat_history"].append({
                            "role": "assistant", "content": err_msg,
                        })
                except Exception as e:
                    err_msg = f"Could not reach backend: {e}"
                    st.error(err_msg)
                    st.session_state["chat_history"].append({
                        "role": "assistant", "content": err_msg,
                    })

    if st.session_state["chat_history"]:
        if st.button("🗑️ Clear Chat History"):
            st.session_state["chat_history"] = []
            st.rerun()
