"""
Streamlit UI — Profile Matching Agent
======================================
Premium conversational interface with state visualization,
agent reasoning display, and interactive candidate cards.
"""

import streamlit as st
import time
from matching_agent import ProfileMatchingAgent, get_all_resumes_with_content
from rag_engine import index_resumes
from mcp_client import MCPClientManager

# ── Page Config ──────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Profile Matcher AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Premium CSS ──────────────────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global */
    .stApp {
        background: linear-gradient(145deg, #0a0a1a 0%, #0f1528 40%, #121a30 100%);
        font-family: 'Inter', sans-serif;
    }
    .main .block-container {
        padding-top: 1.5rem;
        max-width: 1100px;
    }

    /* Title gradient */
    h1 {
        background: linear-gradient(135deg, #667eea 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }

    /* Sidebar */
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d0d20 0%, #111827 100%);
        border-right: 1px solid rgba(102, 126, 234, 0.15);
    }
    div[data-testid="stSidebar"] h1,
    div[data-testid="stSidebar"] h2,
    div[data-testid="stSidebar"] h3 {
        background: none;
        -webkit-text-fill-color: #e2e8f0;
        font-size: 1rem !important;
    }

    /* Chat bubbles */
    .stChatMessage {
        border-radius: 16px;
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.06);
    }
    div[data-testid="stChatMessage"]:has(div[data-testid="chatAvatarIcon-assistant"]) {
        background: rgba(102, 126, 234, 0.08);
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.25);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }

    /* Cards */
    .candidate-card {
        background: linear-gradient(135deg, rgba(30, 30, 60, 0.8), rgba(20, 20, 45, 0.9));
        border: 1px solid rgba(102, 126, 234, 0.2);
        border-radius: 14px;
        padding: 1.2rem;
        margin: 0.6rem 0;
        transition: all 0.3s ease;
    }
    .candidate-card:hover {
        border-color: rgba(102, 126, 234, 0.5);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.15);
        transform: translateY(-2px);
    }
    .score-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .score-high { background: rgba(16, 185, 129, 0.2); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.3); }
    .score-mid { background: rgba(245, 158, 11, 0.2); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.3); }
    .score-low { background: rgba(239, 68, 68, 0.2); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.3); }

    .rec-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .rec-strong_hire { background: rgba(16, 185, 129, 0.15); color: #34d399; }
    .rec-hire { background: rgba(59, 130, 246, 0.15); color: #60a5fa; }
    .rec-maybe { background: rgba(245, 158, 11, 0.15); color: #fbbf24; }
    .rec-no_hire { background: rgba(239, 68, 68, 0.15); color: #f87171; }

    /* State panel */
    .state-panel {
        background: rgba(15, 15, 35, 0.6);
        border: 1px solid rgba(102, 126, 234, 0.12);
        border-radius: 12px;
        padding: 1rem;
    }
    .state-label {
        color: #94a3b8;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 4px;
    }
    .state-value {
        color: #e2e8f0;
        font-size: 0.95rem;
        font-weight: 500;
    }

    /* Expander */
    div[data-testid="stExpander"] {
        border: 1px solid rgba(102, 126, 234, 0.15);
        border-radius: 12px;
        background: rgba(15, 15, 35, 0.4);
    }

    /* Metrics */
    div[data-testid="stMetric"] {
        background: rgba(102, 126, 234, 0.08);
        border: 1px solid rgba(102, 126, 234, 0.15);
        border-radius: 12px;
        padding: 0.8rem;
    }

    /* Info/warning boxes */
    div[data-testid="stAlert"] {
        border-radius: 10px;
    }

    /* Graph diagram container */
    .graph-container {
        background: rgba(15, 15, 35, 0.5);
        border: 1px solid rgba(102, 126, 234, 0.15);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }
    .graph-node {
        display: inline-block;
        padding: 8px 16px;
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 4px;
    }
    .graph-active { background: rgba(102, 126, 234, 0.3); border: 2px solid #667eea; color: #a5b4fc; }
    .graph-done { background: rgba(16, 185, 129, 0.2); border: 1px solid rgba(16, 185, 129, 0.4); color: #6ee7b7; }
    .graph-pending { background: rgba(100, 100, 120, 0.2); border: 1px solid rgba(100, 100, 120, 0.3); color: #94a3b8; }
</style>
""", unsafe_allow_html=True)

# ── Session State Init ───────────────────────────────────────────────────

if "mcp_client" not in st.session_state:
    st.session_state.mcp_client = MCPClientManager()
if "agent" not in st.session_state:
    st.session_state.agent = ProfileMatchingAgent(mcp_client=st.session_state.mcp_client)
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "workflow_run" not in st.session_state:
    st.session_state.workflow_run = False
if "workflow_status" not in st.session_state:
    st.session_state.workflow_status = "idle"  # idle, running, complete

# ── Sidebar ──────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 🎯 Profile Matcher")
    st.caption("AI-Powered Resume Matching Agent")
    st.markdown("---")

    # Index management
    st.markdown("##### 📂 Resume Index")
    resumes = st.session_state.mcp_client.call_tool("list_resumes")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Resumes", len(resumes))
    with col2:
        jds = st.session_state.mcp_client.call_tool("list_job_descriptions")
        st.metric("Job Descs", len(jds))

    if st.button("🔄 Re-Index All", use_container_width=True):
        with st.spinner("Indexing resumes..."):
            resumes_content = get_all_resumes_with_content(st.session_state.mcp_client)
            stats = index_resumes(resumes=resumes_content, force_reindex=True)
        st.success(f"✅ {stats['indexed']} resumes → {stats['chunks_added']} chunks")

    st.markdown("---")

    # Job description selection
    st.markdown("##### 📋 Job Description")
    jd_source = st.radio("Source:", ["Sample JDs", "Paste Text"], horizontal=True, label_visibility="collapsed")

    jd_text = ""
    if jd_source == "Sample JDs":
        if jds:
            selected = st.selectbox("Select JD:", [j["filename"] for j in jds], label_visibility="collapsed")
            if selected:
                selected_path = [j["path"] for j in jds if j["filename"] == selected][0]
                jd_text = st.session_state.mcp_client.call_tool("read_file", {"filepath": selected_path})
                with st.expander("Preview JD", expanded=False):
                    st.text(jd_text[:500] + "..." if len(jd_text) > 500 else jd_text)
        else:
            st.info("No JD files in data/job_descriptions/")
    else:
        jd_text = st.text_area("Paste JD:", height=180, placeholder="Paste your job description here...", label_visibility="collapsed")

    st.markdown("")
    if st.button("🚀 Run Full Matching", use_container_width=True, type="primary", disabled=not jd_text):
        st.session_state.chat_history = []
        st.session_state.workflow_status = "running"
        with st.spinner("🔄 Running matching workflow..."):
            result = st.session_state.agent.run_full_workflow(jd_text)
        st.session_state.workflow_run = True
        st.session_state.workflow_status = "complete"
        from langchain_core.messages import AIMessage
        for msg in result.get("messages", []):
            if isinstance(msg, AIMessage):
                st.session_state.chat_history.append({"role": "assistant", "content": msg.content})
        st.rerun()

    if st.button("🔬 Multi-Round Screen", use_container_width=True, disabled=not jd_text):
        st.session_state.chat_history = []
        st.session_state.workflow_status = "running"
        with st.spinner("🔄 3-round screening..."):
            result = st.session_state.agent.multi_round_screen(jd_text)
        st.session_state.workflow_run = True
        st.session_state.workflow_status = "complete"
        from langchain_core.messages import AIMessage
        for msg in result.get("messages", []):
            if isinstance(msg, AIMessage):
                st.session_state.chat_history.append({"role": "assistant", "content": msg.content})
        st.rerun()

    st.markdown("---")
    st.markdown("##### 💡 Try asking:")
    suggestions = [
        "Compare top 3 candidates",
        "Why is John ranked first?",
        "Interview questions for Sarah",
        "Who has the most React experience?",
        "Candidates with cloud experience",
    ]
    for s in suggestions:
        st.caption(f"• {s}")

# ── Main Content ─────────────────────────────────────────────────────────

st.title("🎯 AI Profile Matching Agent")

# State machine visualization
if st.session_state.workflow_run:
    state = st.session_state.agent.get_state()
    requirements = state.get("requirements", {})
    rankings = state.get("rankings", [])

    # Workflow pipeline visualization
    cols = st.columns(6)
    steps = [
        ("📄", "Parse JD", True),
        ("📋", "Extract", bool(requirements)),
        ("🔍", "Search", bool(state.get("candidates"))),
        ("📊", "Rank", bool(rankings)),
        ("📝", "Report", bool(state.get("report"))),
        ("💬", "Chat", True),
    ]
    for col, (icon, label, done) in zip(cols, steps):
        status = "✅" if done else "⏳"
        col.markdown(f"<div style='text-align:center;padding:8px;border-radius:10px;"
                     f"background:{'rgba(16,185,129,0.12)' if done else 'rgba(100,100,120,0.12)'};"
                     f"border:1px solid {'rgba(16,185,129,0.3)' if done else 'rgba(100,100,120,0.2)'};"
                     f"font-size:0.8rem;color:{'#6ee7b7' if done else '#94a3b8'}'>"
                     f"{icon} {label} {status}</div>", unsafe_allow_html=True)

    st.markdown("")

    # Rankings cards
    if rankings:
        with st.expander(f"📊 Candidate Rankings ({len(rankings)} candidates)", expanded=True):
            for i, r in enumerate(rankings):
                a = r.get("analysis", {})
                score = a.get("overall_score", 0)
                rec = a.get("recommendation", "maybe")
                score_class = "score-high" if score >= 70 else "score-mid" if score >= 50 else "score-low"
                strengths = ", ".join(a.get("strengths", [])[:3]) or "—"
                gaps = ", ".join(a.get("gaps", [])[:2]) or "—"

                st.markdown(f"""<div class="candidate-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
                        <span style="font-size:1.1rem;font-weight:600;color:#e2e8f0">
                            #{i+1} {r.get('candidate_name', 'Unknown')}
                        </span>
                        <div>
                            <span class="score-badge {score_class}">{score}/100</span>
                            <span class="rec-badge rec-{rec}" style="margin-left:8px">{rec.replace('_', ' ')}</span>
                        </div>
                    </div>
                    <div style="font-size:0.82rem;color:#94a3b8">
                        💪 <span style="color:#a5b4fc">{strengths}</span>
                    </div>
                    <div style="font-size:0.82rem;color:#94a3b8;margin-top:4px">
                        ⚠️ <span style="color:#fbbf24">{gaps}</span>
                    </div>
                </div>""", unsafe_allow_html=True)

else:
    st.markdown("""
    <div style="text-align:center;padding:3rem 1rem;color:#64748b">
        <div style="font-size:3rem;margin-bottom:1rem">🎯</div>
        <div style="font-size:1.1rem;color:#94a3b8;margin-bottom:0.5rem">Welcome to Profile Matcher AI</div>
        <div style="font-size:0.85rem">Select a job description in the sidebar and click <b>Run Full Matching</b> to start,<br>or just type a question below.</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("")

# Display chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if prompt := st.chat_input("Ask about candidates, compare profiles, or adjust requirements..."):
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = st.session_state.agent.chat(prompt)
        st.markdown(response)

    st.session_state.chat_history.append({"role": "assistant", "content": response})
