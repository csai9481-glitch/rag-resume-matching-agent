"""
RAG Resume Matching Agent - Streamlit UI
=========================================

Frontend for matching_agent.py

Run:
    streamlit run app.py

Expected project structure:

rag-matching-agent/
│
├── app.py
├── matching_agent.py
├── mcp_client.py              # optional
│
└── data/
    └── chroma_db/
        └── ...
"""

import streamlit as st
import html
import re
import textwrap
from typing import Any, Dict, List


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="RAG Resume Matching Agent",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# IMPORT AGENT
# ============================================================

try:
    import matching_agent

except Exception as error:

    st.error(
        "Could not load matching_agent.py"
    )

    st.code(
        str(error),
        language="text"
    )

    st.stop()


# ============================================================
# SHORTCUTS
# ============================================================

agent = matching_agent


# ============================================================
# HTML / MARKDOWN RENDERING
# ============================================================

def render_html(content: str, unsafe_allow_html: bool = True):
    """Render HTML reliably across Streamlit versions.

    Streamlit's st.html() is used when available so HTML is never displayed
    as literal text. Older Streamlit versions fall back to st.markdown().
    """
    if content is None:
        return

    cleaned = textwrap.dedent(str(content)).strip()

    if not cleaned:
        return

    # Preferred renderer for raw HTML (including <style> blocks).
    # st.html() was added to Streamlit for direct HTML rendering.
    if hasattr(st, "html"):
        st.html(cleaned)
    else:
        st.markdown(
            cleaned,
            unsafe_allow_html=unsafe_allow_html,
        )


# ============================================================
# CUSTOM CSS
# ============================================================

render_html(
    """
    <style>

    /* =====================================================
       GLOBAL
       ===================================================== */

    .stApp {
        background:
            radial-gradient(
                circle at top left,
                rgba(30, 40, 60, 0.22),
                transparent 35%
            ),
            #090d12;
        color: #f5f7fa;
    }

    .main {
        padding-top: 1rem;
    }

    [data-testid="stAppViewContainer"] {
        background-color: #090d12;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    /* =====================================================
       SIDEBAR
       ===================================================== */

    [data-testid="stSidebar"] {
        background:
            linear-gradient(
                180deg,
                #0a0f14 0%,
                #080c11 100%
            );
        border-right: 1px solid #26303a;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1rem;
    }

    .sidebar-title {
        font-size: 1.15rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 1.4rem;
    }

    .sidebar-section {
        font-size: 0.95rem;
        font-weight: 800;
        color: #ffffff;
        margin-top: 1.1rem;
        margin-bottom: 0.7rem;
    }

    .capability {
        font-size: 0.82rem;
        color: #d4dbe3;
        margin: 0.35rem 0;
    }

    .check {
        color: #00e676;
        font-weight: 900;
    }

    /* =====================================================
       HERO
       ===================================================== */

    .hero {
        padding: 0.5rem 0 1rem 0;
    }

    .hero-title {
        font-size: 2rem;
        font-weight: 900;
        letter-spacing: -0.03em;
        color: #ffffff;
        margin-bottom: 0.25rem;
    }

    .hero-title-icon {
        margin-right: 0.35rem;
    }

    .hero-subtitle {
        color: #8fa6bb;
        font-size: 0.95rem;
        line-height: 1.5;
        margin-bottom: 1rem;
    }

    .divider {
        height: 1px;
        background: #29323c;
        margin: 1rem 0 1.2rem 0;
    }

    .tech-line {
        color: #89939e;
        font-size: 0.78rem;
        margin-bottom: 1rem;
    }

    /* =====================================================
       STATUS
       ===================================================== */

    .status {
        border: 1px solid #2d3a45;
        background: #111820;
        border-radius: 5px;
        padding: 0.65rem 0.85rem;
        font-size: 0.78rem;
        margin-bottom: 1.1rem;
    }

    .status-dot {
        color: #00e676;
        font-weight: bold;
    }

    /* =====================================================
       EMPTY STATE
       ===================================================== */

    .empty-card {
        min-height: 220px;
        border-radius: 6px;
        background: #181d25;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 2rem;
        margin: 1rem 0 1.4rem 0;
    }

    .empty-icon {
        font-size: 2rem;
        margin-bottom: 0.5rem;
    }

    .empty-title {
        font-size: 1rem;
        font-weight: 800;
        color: #dfe5eb;
        margin-bottom: 0.6rem;
    }

    .empty-text {
        color: #a6b0ba;
        max-width: 650px;
        font-size: 0.8rem;
        line-height: 1.55;
    }

    /* =====================================================
       EXAMPLES
       ===================================================== */

    .example-title {
        color: #ffffff;
        font-size: 0.95rem;
        font-weight: 800;
        margin-bottom: 0.45rem;
    }

    /* =====================================================
       CHAT
       ===================================================== */

    .user-message {
        background: #171d25;
        border: 1px solid #2b3540;
        border-radius: 6px;
        padding: 0.75rem 0.9rem;
        margin: 0.8rem 0;
        color: #ffffff;
    }

    .assistant-message {
        background: #10151c;
        border: 1px solid #202a34;
        border-radius: 6px;
        padding: 0.9rem;
        margin: 0.8rem 0 1.2rem 0;
        color: #dce3ea;
    }

    .message-label {
        font-size: 0.72rem;
        font-weight: 800;
        color: #8fa6bb;
        margin-bottom: 0.4rem;
    }

    /* =====================================================
       REPORT
       ===================================================== */

    .report-card {
        background: #11161d;
        border: 1px solid #27313b;
        border-radius: 6px;
        padding: 1rem;
        margin: 0.7rem 0;
    }

    .report-title {
        color: #ffffff;
        font-size: 1.1rem;
        font-weight: 900;
        margin-bottom: 0.7rem;
    }

    /* =====================================================
       CANDIDATE CARDS
       ===================================================== */

    .candidate-card {
        background: #0f141a;
        border: 1px solid #2a343e;
        border-radius: 6px;
        padding: 1rem;
        margin: 0.7rem 0;
    }

    .candidate-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1rem;
    }

    .candidate-name {
        font-size: 1rem;
        font-weight: 900;
        color: #ffffff;
    }

    .candidate-rank {
        color: #8e9aa7;
        font-size: 0.72rem;
        margin-bottom: 0.2rem;
    }

    .score {
        color: #43a5ff;
        font-size: 1rem;
        font-weight: 900;
        text-align: right;
    }

    .score-label {
        color: #8b96a2;
        font-size: 0.68rem;
        text-align: right;
    }

    .status-qualified {
        display: inline-block;
        color: #00e676;
        background: rgba(0, 230, 118, 0.12);
        border: 1px solid rgba(0, 230, 118, 0.22);
        border-radius: 4px;
        padding: 0.18rem 0.45rem;
        font-size: 0.68rem;
        font-weight: 800;
    }

    .status-partial {
        display: inline-block;
        color: #ffd54f;
        background: rgba(255, 213, 79, 0.10);
        border: 1px solid rgba(255, 213, 79, 0.20);
        border-radius: 4px;
        padding: 0.18rem 0.45rem;
        font-size: 0.68rem;
        font-weight: 800;
    }

    .status-borderline {
        display: inline-block;
        color: #ffb74d;
        background: rgba(255, 183, 77, 0.10);
        border: 1px solid rgba(255, 183, 77, 0.20);
        border-radius: 4px;
        padding: 0.18rem 0.45rem;
        font-size: 0.68rem;
        font-weight: 800;
    }

    .metric-label {
        color: #7f8a96;
        font-size: 0.68rem;
        margin-bottom: 0.15rem;
    }

    .metric-value {
        color: #e6ebef;
        font-size: 0.78rem;
        font-weight: 700;
    }

    /* =====================================================
       SKILLS
       ===================================================== */

    .skills-title {
        color: #8d99a5;
        font-size: 0.7rem;
        font-weight: 800;
        margin-bottom: 0.35rem;
        text-transform: uppercase;
    }

    .skill-good {
        background: #063d2b;
        color: #58f2a9;
        border-radius: 3px;
        padding: 0.3rem 0.45rem;
        font-size: 0.68rem;
        margin: 0.1rem;
        display: inline-block;
    }

    .skill-bad {
        background: #3e2028;
        color: #ff8295;
        border-radius: 3px;
        padding: 0.3rem 0.45rem;
        font-size: 0.68rem;
        margin: 0.1rem;
        display: inline-block;
    }

    .skill-neutral {
        background: #373a1b;
        color: #dedf78;
        border-radius: 3px;
        padding: 0.3rem 0.45rem;
        font-size: 0.68rem;
        margin: 0.1rem;
        display: inline-block;
    }

    /* =====================================================
       PROGRESS
       ===================================================== */

    .progress-bg {
        background: #252b32;
        height: 7px;
        border-radius: 10px;
        overflow: hidden;
        margin: 0.4rem 0 0.8rem 0;
    }

    .progress-fill {
        height: 100%;
        background: #2089ff;
        border-radius: 10px;
    }

    /* =====================================================
       CHAT INPUT
       ===================================================== */

    [data-testid="stChatInput"] {
        background: #1c2029;
    }

    [data-testid="stChatInput"] textarea {
        color: #ffffff !important;
    }

    /* =====================================================
       BUTTONS
       ===================================================== */

    .stButton > button {
        border-radius: 4px;
        border: 1px solid #34414d;
        background: #111820;
        color: #e4e9ee;
        font-size: 0.75rem;
    }

    .stButton > button:hover {
        border-color: #4a6275;
        color: #ffffff;
    }

    /* =====================================================
       TABLE
       ===================================================== */

    .comparison-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.75rem;
    }

    .comparison-table th,
    .comparison-table td {
        border: 1px solid #2b343d;
        padding: 0.55rem;
        text-align: left;
    }

    .comparison-table th {
        background: #151b22;
        color: #ffffff;
    }

    .comparison-table td {
        color: #d7dde3;
    }

    /* =====================================================
       HIDE STREAMLIT DEFAULT ELEMENTS
       ===================================================== */

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    header {
        background: transparent !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)



# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "has_search" not in st.session_state:
    st.session_state.has_search = False

if "last_report" not in st.session_state:
    st.session_state.last_report = ""

if "query_count" not in st.session_state:
    st.session_state.query_count = 0


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def safe_text(value: Any) -> str:
    """
    Safely convert text for HTML rendering.
    """
    if value is None:
        return ""

    return html.escape(str(value))


def status_class(status: str) -> str:

    value = str(status).upper()

    if value == "QUALIFIED":
        return "status-qualified"

    if value == "PARTIAL":
        return "status-partial"

    return "status-borderline"


def make_skill_html(
    skills: List[str],
    css_class: str
) -> str:

    if not skills:
        return '<span style="color:#727c86;font-size:0.7rem;">None</span>'

    return " ".join(
        f'<span class="{css_class}">{safe_text(skill)}</span>'
        for skill in skills
    )


def render_candidate(candidate: Dict[str, Any], rank: int):

    name = safe_text(
        candidate.get(
            "candidate_name",
            "Unknown"
        )
    )

    score = candidate.get(
        "match_score",
        0
    )

    status = candidate.get(
        "qualification_status",
        "BORDERLINE"
    )

    experience = candidate.get(
        "experience_years",
        0
    )

    semantic = candidate.get(
        "semantic_score",
        0
    )

    skill_score = candidate.get(
        "skill_score",
        0
    )

    experience_score = candidate.get(
        "experience_score",
        0
    )

    nice_score = candidate.get(
        "nice_to_have_score",
        0
    )

    matched = candidate.get(
        "matched_skills",
        []
    )

    missing = candidate.get(
        "missing_skills",
        []
    )

    matched_nice = candidate.get(
        "matched_nice_to_have",
        []
    )

    missing_nice = candidate.get(
        "missing_nice_to_have",
        []
    )

    sections = candidate.get(
        "sections",
        []
    )

    resume_path = candidate.get(
        "resume_path",
        ""
    )

    render_html(
        f"""
        <div class="candidate-card">

            <div class="candidate-header">

                <div>

                    <div class="candidate-rank">
                        #{rank}
                    </div>

                    <div class="candidate-name">
                        {name}
                    </div>

                    <div style="margin-top:0.4rem;">
                        <span class="{status_class(status)}">
                            {safe_text(status)}
                        </span>
                    </div>

                </div>

                <div>

                    <div class="score">
                        {float(score):.2f}%
                    </div>

                    <div class="score-label">
                        Match Score
                    </div>

                </div>

            </div>

            <div style="margin-top:1rem;">

                <div class="progress-bg">

                    <div
                        class="progress-fill"
                        style="width:{max(0, min(100, float(score)))}%;"
                    ></div>

                </div>

            </div>

        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        render_html(
            f"""
            <div class="metric-label">
                Experience
            </div>

            <div class="metric-value">
                {safe_text(experience)} years
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        render_html(
            f"""
            <div class="metric-label">
                Semantic Score
            </div>

            <div class="metric-value">
                {float(semantic):.2f}%
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:

        render_html(
            f"""
            <div class="metric-label">
                Required Skills
            </div>

            <div class="metric-value">
                {float(skill_score):.2f}%
            </div>
            """,
            unsafe_allow_html=True
        )

    with col4:

        render_html(
            f"""
            <div class="metric-label">
                Preferred Skills
            </div>

            <div class="metric-value">
                {float(nice_score):.2f}%
            </div>
            """,
            unsafe_allow_html=True
        )

    render_html(
        '<div class="skills-title">Matched Skills</div>',
        unsafe_allow_html=True
    )

    render_html(
        make_skill_html(
            matched,
            "skill-good"
        ),
        unsafe_allow_html=True
    )

    render_html(
        '<div class="skills-title" style="margin-top:0.65rem;">Missing Skills</div>',
        unsafe_allow_html=True
    )

    render_html(
        make_skill_html(
            missing,
            "skill-bad"
        ),
        unsafe_allow_html=True
    )

    if matched_nice:

        render_html(
            '<div class="skills-title" style="margin-top:0.65rem;">Preferred Skills Matched</div>',
            unsafe_allow_html=True
        )

        render_html(
            make_skill_html(
                matched_nice,
                "skill-neutral"
            ),
            unsafe_allow_html=True
        )

    if missing_nice:

        with st.expander(
            "Missing preferred skills"
        ):

            st.write(
                ", ".join(
                    missing_nice
                )
            )

    with st.expander(
        "Resume evidence"
    ):

        if sections:

            st.write(
                "Relevant sections: "
                + ", ".join(
                    str(x)
                    for x in sections
                )
            )

        excerpts = candidate.get(
            "excerpts",
            []
        )

        if excerpts:

            render_html(
                "**Relevant resume excerpts:**"
            )

            for excerpt in excerpts[:5]:

                st.info(
                    str(excerpt)
                )

        if resume_path:

            st.caption(
                f"Resume: {resume_path}"
            )


def render_rankings():

    rankings = getattr(
        agent,
        "CURRENT_RANKINGS",
        []
    )

    if not rankings:
        return

    render_html(
        "## Candidate Rankings"
    )

    st.caption(
        f"{len(rankings)} candidate(s) found"
    )

    for index, candidate in enumerate(
        rankings[:10],
        start=1
    ):

        render_candidate(
            candidate,
            index
        )


def render_report_text(
    text: str
):

    if not text:
        return

    # --------------------------------------------------------
    # If this is the standard matching report, render cards.
    # --------------------------------------------------------

    if "CANDIDATE MATCHING REPORT" in text:

        render_rankings()

        return

    # --------------------------------------------------------
    # Other reports.
    # --------------------------------------------------------

    render_html(
        '<div class="report-card">',
        unsafe_allow_html=True
    )

    lines = text.splitlines()

    for line in lines:

        stripped = line.strip()

        if not stripped:
            st.write("")
            continue

        if (
            stripped.startswith("CANDIDATE COMPARISON")
            or stripped.startswith("CANDIDATE RANKING EXPLANATION")
            or stripped.startswith("INTERVIEW QUESTIONS")
            or stripped.startswith("RANKING CHANGES")
            or stripped.startswith("FINAL SCREENING RECOMMENDATIONS")
        ):

            render_html(
                f"### {safe_text(stripped)}"
            )

        elif stripped.startswith(
            "================"
        ):

            continue

        elif stripped.startswith(
            "===="
        ):

            continue

        elif stripped.startswith("- "):

            render_html(
                f"- {safe_text(stripped[2:])}"
            )

        elif re.match(
            r"^\d+\.\s",
            stripped
        ):

            render_html(
                safe_text(stripped)
            )

        else:

            render_html(
                safe_text(stripped)
            )

    render_html(
        "</div>",
        unsafe_allow_html=True
    )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    render_html(
        """
        <div class="sidebar-title">
            📋 Agent Capabilities
        </div>
        """,
        unsafe_allow_html=True
    )

    render_html(
        """
        <div class="sidebar-section">
            Part A — Agent Architecture
        </div>

        <div class="capability">
            <span class="check">☑</span>
            Parse Job Description
        </div>

        <div class="capability">
            <span class="check">☑</span>
            Extract Requirements
        </div>

        <div class="capability">
            <span class="check">☑</span>
            Search Resumes
        </div>

        <div class="capability">
            <span class="check">☑</span>
            Rank Candidates
        </div>

        <div class="capability">
            <span class="check">☑</span>
            Generate Report
        </div>

        <div class="capability">
            <span class="check">☑</span>
            Human Feedback
        </div>
        """,
        unsafe_allow_html=True
    )

    render_html(
        """
        <div class="sidebar-section">
            Part B — Interactive Features
        </div>

        <div class="capability">
            <span class="check">☑</span>
            Natural-language queries
        </div>

        <div class="capability">
            <span class="check">☑</span>
            Requirement refinement
        </div>

        <div class="capability">
            <span class="check">☑</span>
            Candidate comparison
        </div>

        <div class="capability">
            <span class="check">☑</span>
            Ranking explanations
        </div>
        """,
        unsafe_allow_html=True
    )

    render_html(
        """
        <div class="sidebar-section">
            Part C — Advanced
        </div>

        <div class="capability">
            <span class="check">☑</span>
            Multi-round screening
        </div>

        <div class="capability">
            <span class="check">☑</span>
            Hire / No-Hire recommendation
        </div>

        <div class="capability">
            <span class="check">☑</span>
            Explainable reports
        </div>
        """,
        unsafe_allow_html=True
    )

    render_html(
        "<hr>",
        unsafe_allow_html=True
    )

    mcp_enabled = getattr(
        agent,
        "MCP_ENABLED",
        False
    )

    if mcp_enabled:

        st.success(
            "MCP integration enabled"
        )

    else:

        st.info(
            "MCP integration disabled"
        )

    if st.button(
        "🗑️ Clear Session",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.session_state.has_search = False
        st.session_state.last_report = ""
        st.session_state.query_count = 0

        # Reset agent globals.

        agent.CURRENT_RANKINGS = []
        agent.CURRENT_REQUIREMENTS = {}
        agent.CONVERSATION_HISTORY = []
        agent.LAST_QUERY = ""

        st.rerun()


# ============================================================
# MAIN HERO
# ============================================================

render_html(
    """
    <div class="hero">

        <div class="hero-title">
            <span class="hero-title-icon">📋</span>
            RAG Resume Matching Agent
        </div>

        <div class="hero-subtitle">
            AI-powered resume matching using RAG, LangGraph,
            ChromaDB, candidate ranking and multi-round screening.
        </div>

    </div>

    <div class="divider"></div>

    <div class="tech-line">
        RAG Resume Matching Agent
        • LangGraph
        • ChromaDB
        • Sentence Transformers
        • MCP
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SYSTEM STATUS
# ============================================================

render_html(
    """
    <div class="status">
        <span class="status-dot">●</span>
        RAG Resume Matching Agent ready
        &nbsp;•&nbsp;
        LangGraph
        &nbsp;•&nbsp;
        ChromaDB
        &nbsp;•&nbsp;
        Sentence Transformers
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# INITIAL EMPTY STATE
# ============================================================

if not st.session_state.has_search:

    render_html(
        """
        <div class="empty-card">

            <div class="empty-icon">
                📄
            </div>

            <div class="empty-title">
                Start matching candidates
            </div>

            <div class="empty-text">
                Describe the role you are hiring for using
                natural language. The agent will extract job
                requirements, search the resume knowledge base,
                rank candidates and explain the results.
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# EXAMPLES
# ============================================================

render_html(
    '<div class="example-title">💬 Try an example</div>',
    unsafe_allow_html=True
)

example_cols = st.columns(3)

example_queries = [
    "Find Python developers with 3+ years",
    "Find Python + AWS developers",
    "Find React developers",
]

for index, example in enumerate(
    example_queries
):

    with example_cols[index]:

        if st.button(
            example,
            use_container_width=True,
            key=f"example_{index}"
        ):

            st.session_state.pending_query = example
            st.rerun()


# ============================================================
# PROCESS QUERY FUNCTION
# ============================================================

def execute_query(query: str):

    if not query:
        return

    st.session_state.has_search = True
    st.session_state.query_count += 1

    # --------------------------------------------------------
    # Store user message.
    # --------------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query,
        }
    )

    # --------------------------------------------------------
    # Run agent.
    # --------------------------------------------------------

    try:

        response = agent.process_query(
            query
        )

        if response is None:
            response = "No response was returned."

        response = str(response)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response,
            }
        )

        st.session_state.last_report = response

    except Exception as error:

        response = (
            "An error occurred while processing the request.\n\n"
            f"{error}"
        )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response,
            }
        )

        st.session_state.last_report = response


# ============================================================
# PENDING EXAMPLE
# ============================================================

if "pending_query" in st.session_state:

    pending = st.session_state.pending_query

    del st.session_state.pending_query

    execute_query(
        pending
    )

    st.rerun()


# ============================================================
# CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    role = message.get(
        "role"
    )

    content = message.get(
        "content",
        ""
    )

    if role == "user":

        render_html(
            f"""
            <div class="user-message">

                <div class="message-label">
                    YOU
                </div>

                {safe_text(content)}

            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        render_html(
            """
            <div class="assistant-message">

                <div class="message-label">
                    AGENT
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )

        # ----------------------------------------------------
        # Render normal report / candidate ranking.
        # ----------------------------------------------------

        render_report_text(
            content
        )


# ============================================================
# ADDITIONAL AGENT INFORMATION
# ============================================================

if st.session_state.has_search:

    requirements = getattr(
        agent,
        "CURRENT_REQUIREMENTS",
        {}
    )

    rankings = getattr(
        agent,
        "CURRENT_RANKINGS",
        []
    )

    if requirements:

        with st.expander(
            "🔎 Current extracted requirements"
        ):

            col1, col2, col3 = st.columns(3)

            with col1:

                render_html(
                    "**Must-have skills**"
                )

                must_have = requirements.get(
                    "must_have",
                    []
                )

                if must_have:
                    for skill in must_have:
                        st.success(
                            skill
                        )
                else:
                    st.write("None")

            with col2:

                render_html(
                    "**Nice-to-have skills**"
                )

                nice = requirements.get(
                    "nice_to_have",
                    []
                )

                if nice:
                    for skill in nice:
                        st.info(
                            skill
                        )
                else:
                    st.write("None")

            with col3:

                render_html(
                    "**Minimum experience**"
                )

                st.metric(
                    "Years",
                    requirements.get(
                        "minimum_experience",
                        0
                    )
                )

    # --------------------------------------------------------
    # Quick actions
    # --------------------------------------------------------

    if rankings:

        render_html(
            "### Quick Actions"
        )

        quick1, quick2, quick3, quick4 = st.columns(4)

        with quick1:

            if st.button(
                "🏆 Compare Top 3",
                use_container_width=True
            ):

                execute_query(
                    "Compare the top 3 matches"
                )

                st.rerun()

        with quick2:

            if st.button(
                "❓ Explain Top Match",
                use_container_width=True
            ):

                top_name = rankings[0].get(
                    "candidate_name",
                    ""
                )

                execute_query(
                    f"Why did {top_name} rank highest?"
                )

                st.rerun()

        with quick3:

            if st.button(
                "🎤 Interview Top Match",
                use_container_width=True
            ):

                top_name = rankings[0].get(
                    "candidate_name",
                    ""
                )

                execute_query(
                    f"Interview questions for {top_name}"
                )

                st.rerun()

        with quick4:

            if st.button(
                "🧪 Final Screening",
                use_container_width=True
            ):

                execute_query(
                    "Run final screening"
                )

                st.rerun()


# ============================================================
# CHAT INPUT
# ============================================================

query = st.chat_input(
    "Ask the resume matching agent..."
)

if query:

    execute_query(
        query
    )

    st.rerun()