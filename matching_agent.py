"""
RAG Resume Matching Agent
=========================

Features
--------
Part A
- LangGraph architecture
- Conversation history
- Job requirements state
- Candidate shortlist
- Candidate reasoning
- RAG resume search
- Requirement extraction
- Candidate comparison
- Interview questions

Part B
- Natural language queries
- Requirement refinement
- Re-ranking
- Ranking explanations

Part C
- Round 1 screening
- Round 2 deep analysis
- Round 3 hire/no-hire
- Explainable reports

MCP
---
Optional integration with mcp_client.py.

The RAG system continues to use ChromaDB for semantic resume search.
MCP is used as an additional filesystem integration layer.
"""

from typing import TypedDict, List, Dict, Any
import re


# ============================================================
# OPTIONAL MCP INTEGRATION
# ============================================================

MCP_ENABLED = False
mcp_client = None

try:
    import mcp_client

    MCP_ENABLED = True

    print("MCP integration available.")

except Exception as error:

    print(
        "MCP integration unavailable:",
        error
    )


# ============================================================
# IMPORTS
# ============================================================

import chromadb

from sentence_transformers import SentenceTransformer

from langgraph.graph import (
    StateGraph,
    START,
    END
)


# ============================================================
# CONFIGURATION
# ============================================================

CHROMA_PATH = "data/chroma_db"

COLLECTION_NAME = "resume_profiles"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# ============================================================
# RAG INITIALIZATION
# ============================================================

print()
print("Loading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

print("Connecting to ChromaDB...")

chroma_client = chromadb.PersistentClient(
    path=CHROMA_PATH
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)

print("RAG system ready.")


# ============================================================
# GLOBAL SESSION STATE
# ============================================================

CURRENT_RANKINGS = []

CURRENT_REQUIREMENTS = {}

CONVERSATION_HISTORY = []

LAST_QUERY = ""


# ============================================================
# KNOWN SKILLS
# ============================================================

KNOWN_SKILLS = [

    "python",
    "django",
    "django rest framework",
    "rest apis",
    "postgresql",
    "redis",

    "java",
    "spring boot",
    "spring",
    "hibernate",
    "mysql",

    "react",
    "javascript",
    "typescript",
    "html",
    "css",

    "sql",
    "excel",
    "pandas",
    "numpy",

    "aws",
    "azure",
    "gcp",

    "docker",
    "kubernetes",
    "jenkins",
    "linux",
    "git",
    "terraform",

    "machine learning",
    "data analysis",
]


# ============================================================
# LANGGRAPH STATE
# ============================================================

class AgentState(TypedDict):

    job_description: str

    requirements: Dict[str, Any]

    candidates: List[Dict[str, Any]]

    rankings: List[Dict[str, Any]]

    report: str

    conversation_history: List[str]

    feedback: str

    screening_round: int

    final_recommendations: List[Dict[str, Any]]

    previous_rankings: List[Dict[str, Any]]

    ranking_changes: List[Dict[str, Any]]


# ============================================================
# TOOL 1
# EXTRACT REQUIREMENTS
# ============================================================

def extract_requirements(jd: str) -> Dict[str, Any]:
    """Extract required/preferred skills and minimum experience."""

    text = re.sub(r"\s+", " ", (jd or "").strip().lower())

    must_words = [
        "required",
        "requirement",
        "mandatory",
        "must have",
        "must-have",
        "essential",
        "needed",
        "need",
        "require",
    ]

    nice_words = [
        "preferred",
        "prefer",
        "nice to have",
        "nice-to-have",
        "bonus",
        "plus",
        "desirable",
    ]

    mentioned_skills = []

    for skill in sorted(KNOWN_SKILLS, key=len, reverse=True):
        skill_lower = skill.lower()

        if " " in skill_lower:
            pattern = rf"(?<!\w){re.escape(skill_lower)}(?!\w)"
        else:
            pattern = rf"\b{re.escape(skill_lower)}\b"

        if re.search(pattern, text):
            mentioned_skills.append(skill)

    must_have = []
    nice_to_have = []

    # Split into clauses so different skills can have
    # different requirement levels.
    clauses = re.split(
        r"(?<=[.!?;])\s+|\s+(?:and|or)\s+",
        text
    )

    for skill in mentioned_skills:
        skill_lower = skill.lower()

        if " " in skill_lower:
            skill_pattern = (
                rf"(?<!\w){re.escape(skill_lower)}(?!\w)"
            )
        else:
            skill_pattern = rf"\b{re.escape(skill_lower)}\b"

        skill_clause = ""

        for clause in clauses:
            if re.search(skill_pattern, clause):
                skill_clause = clause
                break

        if not skill_clause:
            skill_clause = text

        is_nice = any(
            word in skill_clause
            for word in nice_words
        )

        is_must = any(
            word in skill_clause
            for word in must_words
        )

        if is_nice and not is_must:
            nice_to_have.append(skill)
        else:
            must_have.append(skill)

    # --------------------------------------------------------
    # EXPERIENCE
    # --------------------------------------------------------

    minimum_experience = 0.0

    patterns = [
        r"minimum\s+of\s+(\d+(?:\.\d+)?)\s*\+?\s*years?",
        r"at\s+least\s+(\d+(?:\.\d+)?)\s*\+?\s*years?",
        r"(\d+(?:\.\d+)?)\s*\+\s*years?",
        r"(\d+(?:\.\d+)?)\s*years?",
    ]

    for pattern in patterns:
        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:
            minimum_experience = float(
                match.group(1)
            )
            break

    must_have = list(
        dict.fromkeys(must_have)
    )

    nice_to_have = list(
        dict.fromkeys(nice_to_have)
    )

    nice_to_have = [
        skill
        for skill in nice_to_have
        if skill not in must_have
    ]

    return {
        "must_have": must_have,
        "nice_to_have": nice_to_have,
        "minimum_experience": minimum_experience,
    }

# ============================================================
# LANGGRAPH NODE
# PARSE JOB DESCRIPTION
# ============================================================

def parse_job_description(
    state: AgentState
):

    history = list(
        state.get(
            "conversation_history",
            []
        )
    )

    history.append(
        state["job_description"]
    )

    print(
        "\n[1] Parsing Job Description..."
    )

    return {

        "conversation_history":
            history
    }


# ============================================================
# LANGGRAPH NODE
# EXTRACT REQUIREMENTS
# ============================================================

def extract_requirements_node(
    state: AgentState
):

    print(
        "[2] Extracting Requirements..."
    )

    requirements = extract_requirements(
        state["job_description"]
    )

    print(
        "Requirements:",
        requirements
    )

    return {

        "requirements":
            requirements
    }


# ============================================================
# TOOL 2
# RAG SEARCH
# ============================================================

def search_resumes_tool(
    query: str,
    number_of_results: int = 100
):

    print()
    print(
        "Searching ChromaDB..."
    )

    embedding = embedding_model.encode(
        query
    ).tolist()

    results = collection.query(

        query_embeddings=[
            embedding
        ],

        n_results=number_of_results
    )

    documents = results[
        "documents"
    ][0]

    metadatas = results[
        "metadatas"
    ][0]

    distances = results[
        "distances"
    ][0]

    candidates = {}

    for i in range(
        len(documents)
    ):

        metadata = metadatas[i]

        candidate_name = metadata.get(
            "candidate_name",
            "Unknown"
        )

        if candidate_name not in candidates:

            try:

                experience_years = float(
                    metadata.get(
                        "experience_years",
                        0
                    )
                )

            except (
                ValueError,
                TypeError
            ):

                experience_years = 0.0

            candidates[
                candidate_name
            ] = {

                "candidate_name":
                    candidate_name,

                "resume_path":
                    metadata.get(
                        "resume_path",
                        ""
                    ),

                "best_distance":
                    distances[i],

                "skills":
                    metadata.get(
                        "skills",
                        ""
                    ),

                "experience_years":
                    experience_years,

                "sections": [],

                "excerpts": [],
            }

        # Keep best semantic distance.

        if (
            distances[i]
            <
            candidates[
                candidate_name
            ]["best_distance"]
        ):

            candidates[
                candidate_name
            ]["best_distance"] = distances[i]

        section = metadata.get(
            "section",
            "Unknown"
        )

        if section not in candidates[
            candidate_name
        ]["sections"]:

            candidates[
                candidate_name
            ]["sections"].append(
                section
            )

        candidates[
            candidate_name
        ]["excerpts"].append(
            documents[i]
        )

    return list(
        candidates.values()
    )


# ============================================================
# LANGGRAPH NODE
# SEARCH RESUMES
# ============================================================

def search_resumes(
    state: AgentState
):

    print(
        "[3] Searching Resumes..."
    )

    candidates = search_resumes_tool(
        state["job_description"],
        100
    )

    print(
        "Candidates found:",
        len(candidates)
    )

    return {

        "candidates":
            candidates
    }


# ============================================================
# TOOL 3
# RANK CANDIDATES
# ============================================================

def rank_candidates(
    state: AgentState
):

    print(
        "[4] Ranking Candidates..."
    )

    requirements = state[
        "requirements"
    ]

    required_skills = requirements[
        "must_have"
    ]

    nice_skills = requirements[
        "nice_to_have"
    ]

    required_experience = requirements[
        "minimum_experience"
    ]

    candidates = state[
        "candidates"
    ]

    ranked = []

    for original_candidate in candidates:

        # Copy candidate so that repeated searches
        # do not unexpectedly mutate source objects.

        candidate = dict(
            original_candidate
        )

        candidate_skills = str(
            candidate.get(
                "skills",
                ""
            )
        ).lower()

        # ----------------------------------------------------
        # REQUIRED SKILLS
        # ----------------------------------------------------

        matched_skills = []

        missing_skills = []

        for skill in required_skills:

            skill_lower = skill.lower()

            # Word-aware matching.

            if " " in skill_lower:

                matched = (
                    skill_lower
                    in candidate_skills
                )

            else:

                matched = bool(
                    re.search(
                        rf"\b{re.escape(skill_lower)}\b",
                        candidate_skills
                    )
                )

            if matched:

                matched_skills.append(
                    skill
                )

            else:

                missing_skills.append(
                    skill
                )

        # ----------------------------------------------------
        # PREFERRED SKILLS
        # ----------------------------------------------------

        matched_nice = []

        missing_nice = []

        for skill in nice_skills:

            skill_lower = skill.lower()

            if " " in skill_lower:

                matched = (
                    skill_lower
                    in candidate_skills
                )

            else:

                matched = bool(
                    re.search(
                        rf"\b{re.escape(skill_lower)}\b",
                        candidate_skills
                    )
                )

            if matched:

                matched_nice.append(
                    skill
                )

            else:

                missing_nice.append(
                    skill
                )

        # ----------------------------------------------------
        # SKILL SCORE
        # ----------------------------------------------------

        if required_skills:

            skill_score = (

                len(matched_skills)

                /

                len(required_skills)

            ) * 100

        else:

            skill_score = 100

        # ----------------------------------------------------
        # EXPERIENCE SCORE
        # ----------------------------------------------------

        try:

            experience = float(
                candidate.get(
                    "experience_years",
                    0
                )
            )

        except (
            ValueError,
            TypeError
        ):

            experience = 0.0

        if required_experience <= 0:

            experience_score = 100

            experience_gap = 0

        elif experience >= required_experience:

            experience_score = 100

            experience_gap = 0

        else:

            experience_score = (

                experience

                /

                required_experience

            ) * 100

            experience_gap = round(

                required_experience
                -
                experience,

                1
            )

        # ----------------------------------------------------
        # NICE-TO-HAVE SCORE
        # ----------------------------------------------------

        if nice_skills:

            nice_score = (

                len(matched_nice)

                /

                len(nice_skills)

            ) * 100

        else:

            nice_score = 100

        # ----------------------------------------------------
        # SEMANTIC SCORE
        # ----------------------------------------------------

        try:

            distance = float(
                candidate.get(
                    "best_distance",
                    1
                )
            )

        except (
            ValueError,
            TypeError
        ):

            distance = 1.0

        semantic_score = max(

            0,

            100 - (
                distance * 50
            )
        )

        semantic_score = min(
            semantic_score,
            100
        )

        # ----------------------------------------------------
        # FINAL SCORE
        # ----------------------------------------------------

        final_score = (

            semantic_score * 0.45

            +

            skill_score * 0.30

            +

            experience_score * 0.20

            +

            nice_score * 0.05
        )

        final_score = round(

            min(
                final_score,
                100
            ),

            2
        )

        # ----------------------------------------------------
        # QUALIFICATION
        # ----------------------------------------------------

        has_all_required_skills = (

            len(missing_skills) == 0
        )

        meets_experience = (

            experience
            >=
            required_experience
        )

        if (

            has_all_required_skills

            and

            meets_experience
        ):

            qualification_status = (
                "QUALIFIED"
            )

        elif (

            len(matched_skills) > 0

            and

            (
                meets_experience

                or

                has_all_required_skills
            )
        ):

            qualification_status = (
                "PARTIAL"
            )

        else:

            qualification_status = (
                "BORDERLINE"
            )

        # ----------------------------------------------------
        # STRENGTHS
        # ----------------------------------------------------

        strengths = []

        strengths.extend(
            matched_skills
        )

        if meets_experience:

            strengths.append(
                f"{experience} years experience"
            )

        for skill in matched_nice:

            strengths.append(
                f"{skill} (preferred)"
            )

        # ----------------------------------------------------
        # GAPS
        # ----------------------------------------------------

        gaps = []

        if missing_skills:

            gaps.append(

                "Missing: "
                +
                ", ".join(
                    missing_skills
                )
            )

        if experience_gap > 0:

            gaps.append(

                "Experience gap: "
                +
                f"{experience_gap} years"
            )

        if missing_nice:

            gaps.append(

                "Preferred skills missing: "
                +
                ", ".join(
                    missing_nice
                )
            )

        # ----------------------------------------------------
        # SAVE RESULT
        # ----------------------------------------------------

        candidate[
            "matched_skills"
        ] = matched_skills

        candidate[
            "missing_skills"
        ] = missing_skills

        candidate[
            "matched_nice_to_have"
        ] = matched_nice

        candidate[
            "missing_nice_to_have"
        ] = missing_nice

        candidate[
            "experience_gap"
        ] = experience_gap

        candidate[
            "qualification_status"
        ] = qualification_status

        candidate[
            "semantic_score"
        ] = round(
            semantic_score,
            2
        )

        candidate[
            "skill_score"
        ] = round(
            skill_score,
            2
        )

        candidate[
            "experience_score"
        ] = round(
            experience_score,
            2
        )

        candidate[
            "nice_to_have_score"
        ] = round(
            nice_score,
            2
        )

        candidate[
            "match_score"
        ] = final_score

        candidate[
            "strengths"
        ] = strengths

        candidate[
            "gaps"
        ] = gaps

        candidate[
            "must_have_pass"
        ] = (

            has_all_required_skills

            and

            meets_experience
        )

        ranked.append(
            candidate
        )

    # --------------------------------------------------------
    # SORT HIGHEST SCORE FIRST
    # --------------------------------------------------------

    ranked.sort(

        key=lambda x:
            x["match_score"],

        reverse=True
    )

    print(
        "\nRanking:"
    )

    for index, candidate in enumerate(
        ranked,
        start=1
    ):

        print(

            f"{index}. "
            f"{candidate['candidate_name']} "
            f"- "
            f"{candidate['match_score']}% "
            f"[{candidate['qualification_status']}]"
        )

    return {

        "rankings":
            ranked
    }


# ============================================================
# REPORT
# ============================================================

def generate_report(
    state: AgentState
):

    print(
        "\n[5] Generating Report..."
    )

    rankings = state[
        "rankings"
    ]

    lines = []

    lines.append(
        "CANDIDATE MATCHING REPORT"
    )

    lines.append(
        "========================="
    )

    lines.append("")

    for index, candidate in enumerate(
        rankings[:10],
        start=1
    ):

        lines.append(
            f"{index}. "
            f"{candidate['candidate_name']}"
        )

        lines.append(
            f"Match Score: "
            f"{candidate['match_score']}%"
        )

        lines.append(
            f"Qualification Status: "
            f"{candidate['qualification_status']}"
        )

        lines.append(
            f"Experience: "
            f"{candidate['experience_years']} years"
        )

        lines.append(

            "Matched Must-Have Skills: "
            +

            (
                ", ".join(
                    candidate[
                        "matched_skills"
                    ]
                )

                or

                "None"
            )
        )

        lines.append(

            "Missing Must-Have Skills: "
            +

            (
                ", ".join(
                    candidate[
                        "missing_skills"
                    ]
                )

                or

                "None"
            )
        )

        lines.append(

            "Matched Nice-to-Have Skills: "
            +

            (
                ", ".join(
                    candidate[
                        "matched_nice_to_have"
                    ]
                )

                or

                "None"
            )
        )

        lines.append(

            "Missing Nice-to-Have Skills: "
            +

            (
                ", ".join(
                    candidate[
                        "missing_nice_to_have"
                    ]
                )

                or

                "None"
            )
        )

        lines.append(

            "Strengths: "
            +

            (
                "; ".join(
                    candidate[
                        "strengths"
                    ]
                )

                or

                "None"
            )
        )

        lines.append(

            "Gaps: "
            +

            (
                "; ".join(
                    candidate[
                        "gaps"
                    ]
                )

                or

                "None"
            )
        )

        lines.append(

            "Relevant Sections: "
            +

            (
                ", ".join(
                    candidate[
                        "sections"
                    ]
                )

                or

                "None"
            )
        )

        lines.append("")

    return {

        "report":
            "\n".join(lines)
    }


# ============================================================
# HUMAN FEEDBACK
# ============================================================

def human_feedback(
    state: AgentState
):

    print(
        "\n[6] Human Feedback..."
    )

    return {

        "feedback":
            state.get(
                "feedback",
                ""
            )
    }


# ============================================================
# LANGGRAPH
# ============================================================

workflow = StateGraph(
    AgentState
)

workflow.add_node(
    "parse_job_description",
    parse_job_description
)

workflow.add_node(
    "extract_requirements",
    extract_requirements_node
)

workflow.add_node(
    "search_resumes",
    search_resumes
)

workflow.add_node(
    "rank_candidates",
    rank_candidates
)

workflow.add_node(
    "generate_report",
    generate_report
)

workflow.add_node(
    "human_feedback",
    human_feedback
)

workflow.add_edge(
    START,
    "parse_job_description"
)

workflow.add_edge(
    "parse_job_description",
    "extract_requirements"
)

workflow.add_edge(
    "extract_requirements",
    "search_resumes"
)

workflow.add_edge(
    "search_resumes",
    "rank_candidates"
)

workflow.add_edge(
    "rank_candidates",
    "generate_report"
)

workflow.add_edge(
    "generate_report",
    "human_feedback"
)

workflow.add_edge(
    "human_feedback",
    END
)

agent = workflow.compile()


# ============================================================
# MAIN SEARCH FUNCTION
# ============================================================

def run_agent(
    job_description: str
):

    global CURRENT_RANKINGS
    global CURRENT_REQUIREMENTS
    global CONVERSATION_HISTORY
    global LAST_QUERY

    result = agent.invoke({

        "job_description":
            job_description,

        "requirements": {},

        "candidates": [],

        "rankings": [],

        "report": "",

        "conversation_history":
            CONVERSATION_HISTORY.copy(),

        "feedback": "",

        "screening_round": 1,

        "final_recommendations": [],

        "previous_rankings":
            CURRENT_RANKINGS.copy(),

        "ranking_changes": [],
    })

    CURRENT_RANKINGS = result[
        "rankings"
    ]

    CURRENT_REQUIREMENTS = result[
        "requirements"
    ]

    CONVERSATION_HISTORY = result[
        "conversation_history"
    ]

    LAST_QUERY = job_description

    return result


# ============================================================
# TOOL 4
# COMPARE CANDIDATES
# ============================================================

def compare_candidates(
    candidate_ids: list
):

    selected = []

    for candidate in CURRENT_RANKINGS:

        if candidate[
            "candidate_name"
        ] in candidate_ids:

            selected.append(
                candidate
            )

    if not selected:

        return (
            "No matching candidates found."
        )

    lines = []

    lines.append(
        "CANDIDATE COMPARISON"
    )

    lines.append(
        "===================="
    )

    lines.append("")

    for candidate in selected:

        lines.append(
            f"Candidate: "
            f"{candidate['candidate_name']}"
        )

        lines.append(
            f"Match Score: "
            f"{candidate['match_score']}%"
        )

        lines.append(
            f"Status: "
            f"{candidate['qualification_status']}"
        )

        lines.append(
            f"Experience: "
            f"{candidate['experience_years']} years"
        )

        lines.append(

            "Matched Skills: "
            +

            (
                ", ".join(
                    candidate[
                        "matched_skills"
                    ]
                )

                or

                "None"
            )
        )

        lines.append(

            "Missing Skills: "
            +

            (
                ", ".join(
                    candidate[
                        "missing_skills"
                    ]
                )

                or

                "None"
            )
        )

        lines.append(

            "Preferred Skills: "
            +

            (
                ", ".join(
                    candidate[
                        "matched_nice_to_have"
                    ]
                )

                or

                "None"
            )
        )

        lines.append("")

    return "\n".join(lines)


# ============================================================
# TOOL 5
# WHY CANDIDATE RANKED HIGHER
# ============================================================

def explain_candidate_comparison(
    candidate_a: str,
    candidate_b: str
):
    """
    Compare two candidates using their CURRENT ranking.

    The function determines who is actually ranked higher
    instead of assuming candidate_a is ranked higher.
    """

    first = None
    second = None

    # --------------------------------------------------------
    # FIND BOTH CANDIDATES
    # --------------------------------------------------------

    for candidate in CURRENT_RANKINGS:

        name = candidate[
            "candidate_name"
        ]

        if (
            name.lower()
            ==
            candidate_a.lower()
        ):

            first = candidate

        if (
            name.lower()
            ==
            candidate_b.lower()
        ):

            second = candidate

    # --------------------------------------------------------
    # CHECK EXISTENCE
    # --------------------------------------------------------

    if first is None or second is None:

        return (
            "One or both candidates could not be found "
            "in the current rankings."
        )

    # --------------------------------------------------------
    # FIND ACTUAL POSITIONS
    # --------------------------------------------------------

    first_position = None
    second_position = None

    for index, candidate in enumerate(
        CURRENT_RANKINGS,
        start=1
    ):

        if (
            candidate[
                "candidate_name"
            ].lower()
            ==
            first[
                "candidate_name"
            ].lower()
        ):

            first_position = index

        if (
            candidate[
                "candidate_name"
            ].lower()
            ==
            second[
                "candidate_name"
            ].lower()
        ):

            second_position = index

    # --------------------------------------------------------
    # DETERMINE ACTUAL HIGHER CANDIDATE
    # --------------------------------------------------------

    if first_position < second_position:

        higher = first
        lower = second

        higher_position = first_position
        lower_position = second_position

    else:

        higher = second
        lower = first

        higher_position = second_position
        lower_position = first_position

    # --------------------------------------------------------
    # SCORE DIFFERENCE
    # --------------------------------------------------------

    score_difference = round(

        higher[
            "match_score"
        ]

        -

        lower[
            "match_score"
        ],

        2
    )

    # --------------------------------------------------------
    # BUILD RESPONSE
    # --------------------------------------------------------

    lines = []

    lines.append(
        "CANDIDATE RANKING EXPLANATION"
    )

    lines.append(
        "=============================="
    )

    lines.append("")

    # --------------------------------------------------------
    # CURRENT RANKING
    # --------------------------------------------------------

    lines.append(
        "Current ranking:"
    )

    lines.append(

        f"{higher_position}. "
        f"{higher['candidate_name']} - "
        f"{higher['match_score']}%"
    )

    lines.append(

        f"{lower_position}. "
        f"{lower['candidate_name']} - "
        f"{lower['match_score']}%"
    )

    lines.append("")

    # --------------------------------------------------------
    # CORRECT USER ASSUMPTION IF NECESSARY
    # --------------------------------------------------------

    if first_position > second_position:

        lines.append(

            f"Important: "
            f"{first['candidate_name']} is NOT ranked "
            f"higher than "
            f"{second['candidate_name']}."
        )

        lines.append("")

    # --------------------------------------------------------
    # MAIN CONCLUSION
    # --------------------------------------------------------

    lines.append(

        f"{higher['candidate_name']} ranks higher "
        f"than "
        f"{lower['candidate_name']} "
        f"by "
        f"{score_difference} percentage points."
    )

    lines.append("")

    # --------------------------------------------------------
    # EXPERIENCE
    # --------------------------------------------------------

    lines.append(
        "Comparison:"
    )

    if (

        higher[
            "experience_years"
        ]

        >

        lower[
            "experience_years"
        ]
    ):

        lines.append(

            f"- Experience advantage: "
            f"{higher['candidate_name']} has "
            f"{higher['experience_years']} years "
            f"vs "
            f"{lower['experience_years']} years."
        )

    elif (

        lower[
            "experience_years"
        ]

        >

        higher[
            "experience_years"
        ]
    ):

        lines.append(

            f"- Experience advantage: "
            f"{lower['candidate_name']} has "
            f"{lower['experience_years']} years "
            f"vs "
            f"{higher['experience_years']} years."
        )

    else:

        lines.append(

            "- Both candidates have the same "
            "amount of experience."
        )

    # --------------------------------------------------------
    # REQUIRED SKILLS
    # --------------------------------------------------------

    if (

        higher[
            "skill_score"
        ]

        >

        lower[
            "skill_score"
        ]
    ):

        lines.append(

            f"- Required-skill advantage: "
            f"{higher['candidate_name']} scored "
            f"{higher['skill_score']}% vs "
            f"{lower['candidate_name']} "
            f"{lower['skill_score']}%."
        )

    elif (

        lower[
            "skill_score"
        ]

        >

        higher[
            "skill_score"
        ]
    ):

        lines.append(

            f"- Required-skill advantage: "
            f"{lower['candidate_name']} scored "
            f"{lower['skill_score']}% vs "
            f"{higher['candidate_name']} "
            f"{higher['skill_score']}%."
        )

    else:

        lines.append(
            "- Both candidates have the same "
            "required-skill score."
        )

    # --------------------------------------------------------
    # SEMANTIC SCORE
    # --------------------------------------------------------

    if (

        higher[
            "semantic_score"
        ]

        >

        lower[
            "semantic_score"
        ]
    ):

        lines.append(

            f"- Semantic-score advantage: "
            f"{higher['candidate_name']} scored "
            f"{higher['semantic_score']}% vs "
            f"{lower['candidate_name']} "
            f"{lower['semantic_score']}%."
        )

    elif (

        lower[
            "semantic_score"
        ]

        >

        higher[
            "semantic_score"
        ]
    ):

        lines.append(

            f"- Semantic-score advantage: "
            f"{lower['candidate_name']} scored "
            f"{lower['semantic_score']}% vs "
            f"{higher['candidate_name']} "
            f"{higher['semantic_score']}%."
        )

    else:

        lines.append(
            "- Both candidates have the same "
            "semantic score."
        )

    # --------------------------------------------------------
    # EXPERIENCE SCORE
    # --------------------------------------------------------

    if (

        higher[
            "experience_score"
        ]

        >

        lower[
            "experience_score"
        ]
    ):

        lines.append(

            f"- Experience-score advantage: "
            f"{higher['candidate_name']} scored "
            f"{higher['experience_score']}% vs "
            f"{lower['candidate_name']} "
            f"{lower['experience_score']}%."
        )

    elif (

        lower[
            "experience_score"
        ]

        >

        higher[
            "experience_score"
        ]
    ):

        lines.append(

            f"- Experience-score advantage: "
            f"{lower['candidate_name']} scored "
            f"{lower['experience_score']}% vs "
            f"{higher['candidate_name']} "
            f"{higher['experience_score']}%."
        )

    else:

        lines.append(
            "- Both candidates have the same "
            "experience score."
        )

    # --------------------------------------------------------
    # PREFERRED SKILLS
    # --------------------------------------------------------

    if (

        higher[
            "nice_to_have_score"
        ]

        >

        lower[
            "nice_to_have_score"
        ]
    ):

        lines.append(

            f"- Preferred-skill advantage: "
            f"{higher['candidate_name']} scored "
            f"{higher['nice_to_have_score']}% vs "
            f"{lower['candidate_name']} "
            f"{lower['nice_to_have_score']}%."
        )

    elif (

        lower[
            "nice_to_have_score"
        ]

        >

        higher[
            "nice_to_have_score"
        ]
    ):

        lines.append(

            f"- Preferred-skill advantage: "
            f"{lower['candidate_name']} scored "
            f"{lower['nice_to_have_score']}% vs "
            f"{higher['candidate_name']} "
            f"{higher['nice_to_have_score']}%."
        )

    else:

        lines.append(
            "- Both candidates have the same "
            "preferred-skill score."
        )

    # --------------------------------------------------------
    # SKILL DIFFERENCES
    # --------------------------------------------------------

    higher_skills = set(
        higher[
            "matched_skills"
        ]
    )

    lower_skills = set(
        lower[
            "matched_skills"
        ]
    )

    higher_skill_advantage = (

        higher_skills
        -
        lower_skills
    )

    lower_skill_advantage = (

        lower_skills
        -
        higher_skills
    )

    lines.append("")

    lines.append(
        "Skill differences:"
    )

    if higher_skill_advantage:

        lines.append(

            f"- {higher['candidate_name']} "
            f"has additional matched skills: "
            +
            ", ".join(
                sorted(
                    higher_skill_advantage
                )
            )
        )

    if lower_skill_advantage:

        lines.append(

            f"- {lower['candidate_name']} "
            f"has additional matched skills: "
            +
            ", ".join(
                sorted(
                    lower_skill_advantage
                )
            )
        )

    if (

        not higher_skill_advantage

        and

        not lower_skill_advantage
    ):

        lines.append(

            "- Both candidates matched the same "
            "required skills."
        )

    # --------------------------------------------------------
    # SCORING BREAKDOWN
    # --------------------------------------------------------

    lines.append("")

    lines.append(
        "Scoring breakdown:"
    )

    lines.append(

        f"{higher['candidate_name']}: "
        f"semantic={higher['semantic_score']}%, "
        f"skills={higher['skill_score']}%, "
        f"experience={higher['experience_score']}%, "
        f"preferred={higher['nice_to_have_score']}%, "
        f"final={higher['match_score']}%"
    )

    lines.append(

        f"{lower['candidate_name']}: "
        f"semantic={lower['semantic_score']}%, "
        f"skills={lower['skill_score']}%, "
        f"experience={lower['experience_score']}%, "
        f"preferred={lower['nice_to_have_score']}%, "
        f"final={lower['match_score']}%"
    )

    # --------------------------------------------------------
    # FINAL CONCLUSION
    # --------------------------------------------------------

    lines.append("")

    lines.append(
        "Conclusion:"
    )

    lines.append(

        f"{higher['candidate_name']} is currently "
        f"ranked #{higher_position}, while "
        f"{lower['candidate_name']} is ranked "
        f"#{lower_position}."
    )

    return "\n".join(lines)


# ============================================================
# TOOL 6
# INTERVIEW QUESTIONS
# ============================================================

def generate_interview_questions(
    candidate_id: str
):

    candidate = None

    for item in CURRENT_RANKINGS:

        if (

            item[
                "candidate_name"
            ].lower()

            ==

            candidate_id.lower()
        ):

            candidate = item

            break

    if candidate is None:

        return (
            "Candidate not found."
        )

    questions = []

    number = 1

    for skill in candidate[
        "matched_skills"
    ]:

        questions.append(

            f"{number}. "
            f"Explain your practical experience "
            f"with {skill}."
        )

        number += 1

    for skill in candidate[
        "missing_skills"
    ]:

        questions.append(

            f"{number}. "
            f"How would you approach learning "
            f"or implementing {skill}?"
        )

        number += 1

    questions.append(

        f"{number}. "
        f"Describe one challenging project "
        f"you worked on and how you solved "
        f"the problem."
    )

    number += 1

    questions.append(

        f"{number}. "
        f"How do you test and debug your "
        f"production code?"
    )

    return (

        f"INTERVIEW QUESTIONS FOR "
        f"{candidate_id}\n\n"

        +

        "\n".join(
            questions
        )
    )


# ============================================================
# MULTI-ROUND SCREENING
# ============================================================

def perform_screening_rounds():

    if not CURRENT_RANKINGS:

        return []

    # --------------------------------------------------------
    # ROUND 1
    # --------------------------------------------------------

    round_one = CURRENT_RANKINGS[:10]

    # --------------------------------------------------------
    # ROUND 2
    # --------------------------------------------------------

    round_two = []

    for original_candidate in round_one:

        candidate = dict(
            original_candidate
        )

        deep_score = candidate[
            "match_score"
        ]

        # Strong penalty for missing required skills.

        deep_score -= (

            len(
                candidate[
                    "missing_skills"
                ]
            )
            *
            10
        )

        # Penalty for experience gap.

        deep_score -= (

            candidate[
                "experience_gap"
            ]
            *
            5
        )

        deep_score = max(

            0,

            min(

                100,

                round(
                    deep_score,
                    2
                )
            )
        )

        candidate[
            "deep_analysis_score"
        ] = deep_score

        # ----------------------------------------------------
        # ROUND 3 RECOMMENDATION
        # ----------------------------------------------------

        if (

            candidate[
                "qualification_status"
            ]
            ==
            "QUALIFIED"

            and

            candidate[
                "match_score"
            ]
            >=
            70
        ):

            candidate[
                "recommendation"
            ] = "HIRE"

        elif candidate[
            "match_score"
        ] >= 55:

            candidate[
                "recommendation"
            ] = "BORDERLINE"

        else:

            candidate[
                "recommendation"
            ] = "NO-HIRE"

        round_two.append(
            candidate
        )

    # --------------------------------------------------------
    # SORT BY DEEP ANALYSIS
    # --------------------------------------------------------

    round_two.sort(

        key=lambda x:
            x["deep_analysis_score"],

        reverse=True
    )

    return round_two


# ============================================================
# FINAL RECOMMENDATION REPORT
# ============================================================

def final_recommendation_report():

    final_candidates = (
        perform_screening_rounds()
    )

    if not final_candidates:

        return (
            "Please search for candidates first."
        )

    lines = []

    lines.append(
        "FINAL SCREENING RECOMMENDATIONS"
    )

    lines.append(
        "================================"
    )

    lines.append("")

    for index, candidate in enumerate(
        final_candidates,
        start=1
    ):

        lines.append(

            f"{index}. "
            f"{candidate['candidate_name']}"
        )

        lines.append(

            f"Match Score: "
            f"{candidate['match_score']}%"
        )

        lines.append(

            f"Deep Analysis Score: "
            f"{candidate['deep_analysis_score']}%"
        )

        lines.append(

            f"Recommendation: "
            f"{candidate['recommendation']}"
        )

        lines.append(

            "Strengths: "
            +

            (
                "; ".join(
                    candidate[
                        "strengths"
                    ]
                )

                or

                "None"
            )
        )

        lines.append(

            "Gaps: "
            +

            (
                "; ".join(
                    candidate[
                        "gaps"
                    ]
                )

                or

                "None"
            )
        )

        lines.append("")

    return "\n".join(lines)


# ============================================================
# RANKING CHANGE EXPLANATION
# ============================================================

def explain_ranking_changes(
    old_rankings,
    new_rankings
):

    old_positions = {}

    new_positions = {}

    for index, candidate in enumerate(
        old_rankings,
        start=1
    ):

        old_positions[
            candidate[
                "candidate_name"
            ]
        ] = index

    for index, candidate in enumerate(
        new_rankings,
        start=1
    ):

        new_positions[
            candidate[
                "candidate_name"
            ]
        ] = index

    lines = []

    lines.append(
        "RANKING CHANGES"
    )

    lines.append(
        "================"
    )

    lines.append("")

    changes_found = False

    # --------------------------------------------------------
    # EXISTING + NEW CANDIDATES
    # --------------------------------------------------------

    for candidate in new_rankings:

        name = candidate[
            "candidate_name"
        ]

        old_position = old_positions.get(
            name
        )

        new_position = new_positions[
            name
        ]

        if old_position is None:

            changes_found = True

            lines.append(
                f"{name}: new candidate at position "
                f"{new_position}"
            )

        elif old_position != new_position:

            changes_found = True

            if new_position < old_position:

                direction = "MOVED UP"

            else:

                direction = "MOVED DOWN"

            lines.append(

                f"{name}: "
                f"{old_position} -> "
                f"{new_position} "
                f"({direction})"
            )

    # --------------------------------------------------------
    # CANDIDATES THAT DISAPPEARED
    # --------------------------------------------------------

    for candidate in old_rankings:

        name = candidate[
            "candidate_name"
        ]

        if name not in new_positions:

            changes_found = True

            lines.append(
                f"{name}: removed from current shortlist"
            )

    if not changes_found:

        lines.append(
            "No ranking positions changed."
        )

    lines.append("")

    lines.append(
        "Updated requirements:"
    )

    must_have = CURRENT_REQUIREMENTS.get(
        "must_have",
        []
    )

    nice_to_have = CURRENT_REQUIREMENTS.get(
        "nice_to_have",
        []
    )

    minimum_experience = CURRENT_REQUIREMENTS.get(
        "minimum_experience",
        0
    )

    lines.append(

        "Must-have: "
        +

        (
            ", ".join(
                must_have
            )

            or

            "None"
        )
    )

    lines.append(

        "Nice-to-have: "
        +

        (
            ", ".join(
                nice_to_have
            )

            or

            "None"
        )
    )

    lines.append(

        "Minimum experience: "
        +

        str(
            minimum_experience
        )

        +

        " years"
    )

    lines.append("")

    lines.append(
        "Current ranking after refinement:"
    )

    for index, candidate in enumerate(
        new_rankings[:10],
        start=1
    ):

        lines.append(

            f"{index}. "
            f"{candidate['candidate_name']} - "
            f"{candidate['match_score']}% "
            f"[{candidate['qualification_status']}]"
        )

    return "\n".join(lines)


# ============================================================
# REQUIREMENT REFINEMENT
# ============================================================

def refine_requirements(
    refinement: str
):

    global CURRENT_REQUIREMENTS
    global CURRENT_RANKINGS
    global LAST_QUERY
    global CONVERSATION_HISTORY

    if not CURRENT_REQUIREMENTS:

        return (
            "Please perform a search first."
        )

    # --------------------------------------------------------
    # SAVE OLD RANKINGS
    # --------------------------------------------------------

    old_rankings = [

        dict(candidate)

        for candidate
        in CURRENT_RANKINGS
    ]

    # --------------------------------------------------------
    # EXTRACT NEW REQUIREMENTS
    # --------------------------------------------------------

    new_requirements = extract_requirements(
        refinement
    )

    # --------------------------------------------------------
    # ADD MANDATORY REQUIREMENTS
    # --------------------------------------------------------

    for skill in new_requirements[
        "must_have"
    ]:

        if skill not in CURRENT_REQUIREMENTS[
            "must_have"
        ]:

            CURRENT_REQUIREMENTS[
                "must_have"
            ].append(
                skill
            )

        # If previously preferred,
        # promote it to mandatory.

        if skill in CURRENT_REQUIREMENTS[
            "nice_to_have"
        ]:

            CURRENT_REQUIREMENTS[
                "nice_to_have"
            ].remove(
                skill
            )

    # --------------------------------------------------------
    # ADD PREFERRED REQUIREMENTS
    # --------------------------------------------------------

    for skill in new_requirements[
        "nice_to_have"
    ]:

        if (

            skill not in
            CURRENT_REQUIREMENTS[
                "must_have"
            ]

            and

            skill not in
            CURRENT_REQUIREMENTS[
                "nice_to_have"
            ]
        ):

            CURRENT_REQUIREMENTS[
                "nice_to_have"
            ].append(
                skill
            )

    # --------------------------------------------------------
    # UPDATE EXPERIENCE
    # --------------------------------------------------------

    if (

        new_requirements[
            "minimum_experience"
        ]

        >

        0
    ):

        CURRENT_REQUIREMENTS[
            "minimum_experience"
        ] = new_requirements[
            "minimum_experience"
        ]

    # --------------------------------------------------------
    # BUILD FRESH RAG QUERY
    # --------------------------------------------------------

    must_have = CURRENT_REQUIREMENTS.get(
        "must_have",
        []
    )

    nice_to_have = CURRENT_REQUIREMENTS.get(
        "nice_to_have",
        []
    )

    minimum_experience = CURRENT_REQUIREMENTS.get(
        "minimum_experience",
        0
    )

    query_parts = []

    if must_have:

        query_parts.append(
            " ".join(
                must_have
            )
        )

    if nice_to_have:

        query_parts.append(
            "preferred "
            +
            " ".join(
                nice_to_have
            )
        )

    if minimum_experience > 0:

        query_parts.append(
            f"{minimum_experience}+ years experience"
        )

    updated_query = " ".join(
        query_parts
    ).strip()

    # --------------------------------------------------------
    # FALLBACK TO PREVIOUS QUERY
    # --------------------------------------------------------

    if not updated_query:

        updated_query = LAST_QUERY

    print()
    print(
        "[REFINEMENT] Updated requirements:"
    )

    print(
        CURRENT_REQUIREMENTS
    )

    print()
    print(
        "[REFINEMENT] Running fresh RAG search..."
    )

    # --------------------------------------------------------
    # FRESH RAG SEARCH
    #
    # IMPORTANT:
    # We do NOT simply re-rank CURRENT_RANKINGS.
    #
    # We search ChromaDB again so candidates that were
    # previously outside the shortlist can now appear.
    # --------------------------------------------------------

    candidates = search_resumes_tool(
        updated_query,
        100
    )

    print(
        "[REFINEMENT] Fresh candidates found:",
        len(candidates)
    )

    # --------------------------------------------------------
    # RE-RANK WITH UPDATED REQUIREMENTS
    # --------------------------------------------------------

    state = {

        "job_description":
            updated_query,

        "requirements":
            CURRENT_REQUIREMENTS,

        "candidates":
            candidates,

        "rankings": [],

        "report": "",

        "conversation_history":
            CONVERSATION_HISTORY.copy(),

        "feedback": "",

        "screening_round": 1,

        "final_recommendations": [],

        "previous_rankings":
            old_rankings,

        "ranking_changes": [],
    }

    result = rank_candidates(
        state
    )

    CURRENT_RANKINGS = result[
        "rankings"
    ]

    LAST_QUERY = updated_query

    # --------------------------------------------------------
    # SAVE CONVERSATION
    # --------------------------------------------------------

    CONVERSATION_HISTORY.append(
        refinement
    )

    # --------------------------------------------------------
    # RETURN EXPLANATION
    # --------------------------------------------------------

    return explain_ranking_changes(

        old_rankings,

        CURRENT_RANKINGS
    )


# ============================================================
# GET CANDIDATE NAMES
# ============================================================

def get_candidate_names(
    text: str
):

    names = []

    text_lower = text.lower()

    for candidate in CURRENT_RANKINGS:

        name = candidate[
            "candidate_name"
        ]

        if name.lower() in text_lower:

            names.append(
                name
            )

    return names


# ============================================================
# CONVERSATIONAL ROUTER
# ============================================================

def process_query(
    query: str
):

    query_lower = query.lower()

    # --------------------------------------------------------
    # TOP 3
    # --------------------------------------------------------

    if (

        "compare" in query_lower

        and

        (
            "top 3" in query_lower
            or
            "top three" in query_lower
        )
    ):

        names = [

            c[
                "candidate_name"
            ]

            for c
            in CURRENT_RANKINGS[:3]
        ]

        return compare_candidates(
            names
        )

    # --------------------------------------------------------
    # SPECIFIC COMPARISON
    # --------------------------------------------------------

    if "compare" in query_lower:

        names = get_candidate_names(
            query
        )

        if len(names) >= 2:

            return compare_candidates(
                names[:5]
            )

    # --------------------------------------------------------
    # WHY
    # --------------------------------------------------------

    if (

        "why did" in query_lower

        or

        "why is" in query_lower

        or

        "why does" in query_lower
    ):

        names = get_candidate_names(
            query
        )

        if len(names) >= 2:

            return explain_candidate_comparison(

                names[0],

                names[1]
            )

    # --------------------------------------------------------
    # INTERVIEW
    # --------------------------------------------------------

    if (

        "interview" in query_lower

        or

        "screening questions" in query_lower
    ):

        names = get_candidate_names(
            query
        )

        if names:

            return generate_interview_questions(
                names[0]
            )

        if CURRENT_RANKINGS:

            return generate_interview_questions(

                CURRENT_RANKINGS[0][
                    "candidate_name"
                ]
            )

    # --------------------------------------------------------
    # FINAL SCREENING
    # --------------------------------------------------------

    if (

        "final screening" in query_lower

        or

        "run screening" in query_lower

        or

        "hire recommendation" in query_lower
    ):

        return final_recommendation_report()

    # --------------------------------------------------------
    # REQUIREMENT REFINEMENT
    # --------------------------------------------------------

    refinement_words = [

        "now require",

        "also require",

        "add ",

        "change requirement",

        "update requirement",

        "also need",

        "now prefer",

        "require ",

        "minimum experience",

    ]

    if (

        CURRENT_RANKINGS

        and

        any(

            word in query_lower

            for word
            in refinement_words
        )
    ):

        return refine_requirements(
            query
        )

    # --------------------------------------------------------
    # NEW SEARCH
    # --------------------------------------------------------

    result = run_agent(
        query
    )

    return result[
        "report"
    ]


# ============================================================
# CLI
# ============================================================

def start_chat():

    print()

    print(
        "=========================================="
    )

    print(
        "       RAG RESUME MATCHING AGENT"
    )

    print(
        "=========================================="
    )

    print()

    print(
        f"MCP: "
        f"{'ENABLED' if MCP_ENABLED else 'DISABLED'}"
    )

    print()

    print(
        "Examples:"
    )

    print(
        "Find Python developers with 3+ years"
    )

    print(
        "Compare the top 3 matches"
    )

    print(
        "Why did Rahul Kumar rank higher than Arjun Mehta?"
    )

    print(
        "Now require React"
    )

    print(
        "Interview questions for Rahul Kumar"
    )

    print(
        "Run final screening"
    )

    print()

    while True:

        query = input(
            "You: "
        ).strip()

        if not query:

            continue

        if query.lower() in [

            "exit",

            "quit",

            "bye"
        ]:

            print(
                "Goodbye!"
            )

            break

        print()

        try:

            response = process_query(
                query
            )

            print(
                response
            )

        except Exception as error:

            print(
                "ERROR:",
                error
            )

        print()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    start_chat()