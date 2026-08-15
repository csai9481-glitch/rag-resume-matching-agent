import re
import streamlit as st

from matching_agent import (
    run_agent,
    compare_candidates,
    explain_candidate_comparison,
    generate_interview_questions,
    perform_screening_rounds,
    final_recommendation_report,
    refine_requirements,
)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="RAG Resume Matching Agent",
    page_icon="👔",
    layout="wide",
)


# ============================================================
# CUSTOM STYLE
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 36px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 17px;
        color: #666666;
        margin-bottom: 25px;
    }

    .result-box {
        padding: 18px;
        border-radius: 10px;
        border: 1px solid #dddddd;
        margin-bottom: 12px;
        background-color: #fafafa;
    }

    .candidate-name {
        font-size: 20px;
        font-weight: 700;
    }

    .score {
        font-size: 18px;
        font-weight: 600;
    }

    .section-title {
        font-size: 24px;
        font-weight: 700;
        margin-top: 20px;
        margin-bottom: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">👔 RAG Resume Matching Agent</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    "AI-powered resume matching using RAG, LangGraph, "
    "candidate ranking, comparison and screening."
    "</div>",
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("📋 Agent Capabilities")

    st.markdown(
        """
### Part A — Agent Architecture

✅ Parse Job Description  
✅ Extract Requirements  
✅ Search Resumes  
✅ Rank Candidates  
✅ Generate Report  
✅ Human Feedback  

### Part B — Interactive Features

✅ Natural-language queries  
✅ Requirement refinement  
✅ Candidate comparison  
✅ Ranking explanations  

### Part C — Advanced

✅ Multi-round screening  
✅ Interview questions  
✅ Final recommendation
"""
    )

    st.divider()

    st.subheader("💡 Example Queries")

    examples = [
        "Find me Python developers with 3+ years experience and Django",
        "Compare the top 3 candidates",
        "Why did Rahul Kumar rank higher than Arjun Mehta?",
        "Now require React",
        "Interview questions for Rahul Kumar",
        "Run final screening",
        "Final recommendation",
    ]

    for example in examples:
        st.code(example)


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ============================================================
# GET CURRENT CANDIDATES
# ============================================================

def get_current_candidate_names():

    try:

        from matching_agent import CURRENT_RANKINGS

        return [
            candidate["candidate_name"]
            for candidate in CURRENT_RANKINGS
        ]

    except Exception:

        return []


# ============================================================
# INTENT DETECTION
# ============================================================

def detect_intent(query):

    text = query.lower().strip()

    # --------------------------------------------------------
    # FINAL RECOMMENDATION
    # --------------------------------------------------------

    if (
        "final recommendation" in text
        or "hire or no hire" in text
        or "hire/no-hire" in text
        or "recommendation" in text
    ):
        return "recommendation"

    # --------------------------------------------------------
    # SCREENING
    # --------------------------------------------------------

    if (
        "final screening" in text
        or "run screening" in text
        or "screen candidates" in text
        or "multi-round" in text
        or "multi round" in text
    ):
        return "screening"

    # --------------------------------------------------------
    # COMPARISON
    # --------------------------------------------------------

    if (
        "compare" in text
        or "comparison" in text
        or "side by side" in text
    ):
        return "compare"

    # --------------------------------------------------------
    # RANKING EXPLANATION
    # --------------------------------------------------------

    if (
        ("why" in text and "rank" in text)
        or "why did" in text
        or "rank higher" in text
        or "ranked higher" in text
    ):
        return "explain"

    # --------------------------------------------------------
    # INTERVIEW
    # --------------------------------------------------------

    if (
        "interview" in text
        and (
            "question" in text
            or "questions" in text
            or "screening question" in text
        )
    ):
        return "interview"

    # --------------------------------------------------------
    # REQUIREMENT REFINEMENT
    # --------------------------------------------------------

    refinement_words = [
        "now require",
        "also require",
        "add ",
        "remove ",
        "instead require",
        "change requirement",
        "make ",
        "prefer ",
        "minimum experience",
    ]

    if any(word in text for word in refinement_words):

        return "refine"

    # --------------------------------------------------------
    # DEFAULT
    # --------------------------------------------------------

    return "search"


# ============================================================
# EXTRACT CANDIDATE NAMES
# ============================================================

def extract_candidate_names(query):

    names = get_current_candidate_names()

    found = []

    query_lower = query.lower()

    for name in names:

        if name.lower() in query_lower:

            found.append(name)

    return found


# ============================================================
# SEARCH RESULT FORMATTER
# ============================================================

def format_search_result(result):

    if not isinstance(result, dict):

        return str(result)

    report = result.get("report")

    if report:

        return report

    return str(result)


# ============================================================
# SCREENING FORMATTER
# ============================================================

def format_screening_result(screening_result):

    if not isinstance(screening_result, list):

        return str(screening_result)

    output = []

    output.append("## MULTI-ROUND SCREENING")
    output.append("")
    output.append(
        "Candidates were evaluated using the current job requirements."
    )
    output.append("")

    for index, item in enumerate(
        screening_result,
        start=1
    ):

        if not isinstance(item, dict):

            output.append(str(item))
            continue

        name = item.get(
            "candidate_name",
            "Unknown"
        )

        score = item.get(
            "match_score",
            "N/A"
        )

        status = item.get(
            "qualification_status",
            "N/A"
        )

        output.append(
            f"### {index}. {name}"
        )

        output.append(
            f"**Score:** {score}%  "
            f"**Status:** {status}"
        )

        output.append("")

    return "\n".join(output)


# ============================================================
# PROCESS USER QUERY
# ============================================================

def process_user_query(query):

    intent = detect_intent(query)

    # ========================================================
    # NEW SEARCH
    # ========================================================

    if intent == "search":

        result = run_agent(query)

        return format_search_result(result)

    # ========================================================
    # COMPARE
    # ========================================================

    if intent == "compare":

        names = extract_candidate_names(query)

        current_names = get_current_candidate_names()

        text = query.lower()

        if "top 3" in text:

            names = current_names[:3]

        elif "top three" in text:

            names = current_names[:3]

        elif not names:

            names = current_names[:3]

        if not names:

            return (
                "Please perform a candidate search first "
                "before comparing candidates."
            )

        return compare_candidates(names)

    # ========================================================
    # EXPLAIN RANKING
    # ========================================================

    if intent == "explain":

        names = extract_candidate_names(query)

        if len(names) >= 2:

            return explain_candidate_comparison(
                names[0],
                names[1],
            )

        match = re.search(
            r"([A-Za-z]+(?:\s+[A-Za-z]+)?)"
            r"\s+(?:vs|versus)"
            r"\s+"
            r"([A-Za-z]+(?:\s+[A-Za-z]+)?)",
            query,
            re.IGNORECASE,
        )

        if match:

            return explain_candidate_comparison(
                match.group(1).strip(),
                match.group(2).strip(),
            )

        return (
            "Please mention two candidates.\n\n"
            "Example:\n\n"
            "Why did Rahul Kumar rank higher than "
            "Arjun Mehta?"
        )

    # ========================================================
    # INTERVIEW QUESTIONS
    # ========================================================

    if intent == "interview":

        names = extract_candidate_names(query)

        if not names:

            return (
                "Please specify a candidate.\n\n"
                "Example:\n\n"
                "Interview questions for Rahul Kumar"
            )

        return generate_interview_questions(
            names[0]
        )

    # ========================================================
    # REQUIREMENT REFINEMENT
    # ========================================================

    if intent == "refine":

        return refine_requirements(query)

    # ========================================================
    # SCREENING
    # ========================================================

    if intent == "screening":

        screening_result = perform_screening_rounds()

        return format_screening_result(
            screening_result
        )

    # ========================================================
    # FINAL RECOMMENDATION
    # ========================================================

    if intent == "recommendation":

        return str(
            final_recommendation_report()
        )

    return (
        "I could not determine the requested action."
    )


# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


# ============================================================
# CHAT INPUT
# ============================================================

user_query = st.chat_input(
    "Ask the resume matching agent..."
)


# ============================================================
# PROCESS NEW MESSAGE
# ============================================================

if user_query:

    # --------------------------------------------------------
    # USER MESSAGE
    # --------------------------------------------------------

    with st.chat_message("user"):

        st.markdown(user_query)

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_query,
        }
    )

    # --------------------------------------------------------
    # AGENT RESPONSE
    # --------------------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner(
            "🤖 Agent is analyzing..."
        ):

            try:

                response = process_user_query(
                    user_query
                )

                st.markdown(response)

            except Exception as error:

                response = (
                    "❌ **Error while processing "
                    "your request:**\n\n"
                    f"```text\n{error}\n```"
                )

                st.error(response)

    # --------------------------------------------------------
    # SAVE RESPONSE
    # --------------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
        }
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "RAG Resume Matching Agent • "
    "LangGraph • ChromaDB • Streamlit"
)