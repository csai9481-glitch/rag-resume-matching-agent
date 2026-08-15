"""
RAG Resume Matching Agent
=========================

Assignment features:

Part A
------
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
------
- Natural language queries
- Requirement refinement
- Re-ranking
- Ranking explanations

Part C
------
- Round 1 screening
- Round 2 deep analysis
- Round 3 hire/no-hire
- Explainable reports
"""

from typing import TypedDict, List, Dict, Any
import re

import chromadb
from sentence_transformers import SentenceTransformer

from langgraph.graph import StateGraph, START, END


# ============================================================
# CONFIGURATION
# ============================================================

CHROMA_PATH = "data/chroma_db"

# IMPORTANT:
# This must match the collection created by your resume_rag.py.
COLLECTION_NAME = "resume_profiles"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# ============================================================
# RAG INITIALIZATION
# ============================================================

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
# TOOL 1:
# EXTRACT REQUIREMENTS
# ============================================================

def extract_requirements(jd: str) -> Dict[str, Any]:

    text = jd.lower()

    must_words = [
        "required",
        "requirement",
        "mandatory",
        "must have",
        "must-have",
        "essential",
        "needed",
        "need",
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

    for skill in KNOWN_SKILLS:

        if skill.lower() in text:

            mentioned_skills.append(skill)

    must_have = []

    nice_to_have = []

    for skill in mentioned_skills:

        pattern = re.escape(skill)

        match = re.search(
            rf".{{0,100}}{pattern}.{{0,100}}",
            text
        )

        context = (
            match.group(0)
            if match
            else text
        )

        if any(
            word in context
            for word in nice_words
        ):

            nice_to_have.append(skill)

        elif any(
            word in context
            for word in must_words
        ):

            must_have.append(skill)

        else:

            # Natural language search:
            # "Find Python developers"
            # means Python is a requirement.

            must_have.append(skill)

    # --------------------------------------------------------
    # EXPERIENCE
    # --------------------------------------------------------

    minimum_experience = 0.0

    patterns = [

        r"(\d+(?:\.\d+)?)\s*\+\s*years",

        r"minimum\s+of\s+(\d+(?:\.\d+)?)\s*years",

        r"at\s+least\s+(\d+(?:\.\d+)?)\s*years",

        r"(\d+(?:\.\d+)?)\s*years",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text
        )

        if match:

            minimum_experience = float(
                match.group(1)
            )

            break

    # Remove duplicates.

    must_have = list(
        dict.fromkeys(
            must_have
        )
    )

    nice_to_have = list(
        dict.fromkeys(
            nice_to_have
        )
    )

    # A skill cannot be in both lists.

    nice_to_have = [
        skill
        for skill in nice_to_have
        if skill not in must_have
    ]

    return {

        "must_have": must_have,

        "nice_to_have": nice_to_have,

        "minimum_experience":
            minimum_experience,
    }


# ============================================================
# LANGGRAPH NODE:
# PARSE JD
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
# LANGGRAPH NODE:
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
# TOOL 2:
# RAG SEARCH
# ============================================================

def search_resumes_tool(
    query: str,
    number_of_results: int = 100
):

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
                    float(
                        metadata.get(
                            "experience_years",
                            0
                        )
                    ),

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
# LANGGRAPH NODE:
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
# RANKING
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

    for candidate in candidates:

        candidate_skills = (
            candidate["skills"]
            .lower()
        )

        # ----------------------------------------------------
        # REQUIRED SKILLS
        # ----------------------------------------------------

        matched_skills = []

        missing_skills = []

        for skill in required_skills:

            if skill.lower() in candidate_skills:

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

            if skill.lower() in candidate_skills:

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

        experience = candidate[
            "experience_years"
        ]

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
                - experience,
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

        distance = candidate[
            "best_distance"
        ]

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
            experience >=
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

    # Highest score first.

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
                or "None"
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
                or "None"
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
                or "None"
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
                or "None"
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
                or "None"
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
                or "None"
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
                or "None"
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
# TOOL 3:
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
                or "None"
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
                or "None"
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
                or "None"
            )
        )

        lines.append("")

    return "\n".join(lines)


# ============================================================
# TOOL 4:
# WHY CANDIDATE A RANKED HIGHER
# ============================================================

def explain_candidate_comparison(
    candidate_a: str,
    candidate_b: str
):

    first = None

    second = None

    for candidate in CURRENT_RANKINGS:

        if (
            candidate[
                "candidate_name"
            ].lower()
            ==
            candidate_a.lower()
        ):

            first = candidate

        if (
            candidate[
                "candidate_name"
            ].lower()
            ==
            candidate_b.lower()
        ):

            second = candidate

    if first is None or second is None:

        return (
            "One or both candidates "
            "could not be found."
        )

    lines = []

    lines.append(
        f"WHY {first['candidate_name']} "
        f"RANKED ABOVE "
        f"{second['candidate_name']}"
    )

    lines.append(
        "=" * 55
    )

    lines.append("")

    lines.append(
        f"{first['candidate_name']}: "
        f"{first['match_score']}%"
    )

    lines.append(
        f"{second['candidate_name']}: "
        f"{second['match_score']}%"
    )

    lines.append("")

    # Experience.

    if (
        first["experience_years"]
        >
        second["experience_years"]
    ):

        lines.append(
            f"Experience advantage: "
            f"{first['candidate_name']} "
            f"has "
            f"{first['experience_years']} "
            f"years versus "
            f"{second['experience_years']}."
        )

    elif (
        second["experience_years"]
        >
        first["experience_years"]
    ):

        lines.append(
            f"Experience advantage: "
            f"{second['candidate_name']} "
            f"has "
            f"{second['experience_years']} "
            f"years versus "
            f"{first['experience_years']}."
        )

    else:

        lines.append(
            "Both candidates have the "
            "same experience."
        )

    # Skills.

    first_skills = set(
        first["matched_skills"]
    )

    second_skills = set(
        second["matched_skills"]
    )

    first_advantage = (
        first_skills
        -
        second_skills
    )

    second_advantage = (
        second_skills
        -
        first_skills
    )

    if first_advantage:

        lines.append(
            f"Skill advantage for "
            f"{first['candidate_name']}: "
            +
            ", ".join(
                sorted(
                    first_advantage
                )
            )
        )

    if second_advantage:

        lines.append(
            f"Skill advantage for "
            f"{second['candidate_name']}: "
            +
            ", ".join(
                sorted(
                    second_advantage
                )
            )
        )

    # Scoring.

    lines.append("")

    lines.append(
        "Scoring breakdown:"
    )

    lines.append(
        f"{first['candidate_name']}: "
        f"semantic={first['semantic_score']}%, "
        f"skills={first['skill_score']}%, "
        f"experience={first['experience_score']}%"
    )

    lines.append(
        f"{second['candidate_name']}: "
        f"semantic={second['semantic_score']}%, "
        f"skills={second['skill_score']}%, "
        f"experience={second['experience_score']}%"
    )

    return "\n".join(lines)


# ============================================================
# TOOL 5:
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
            f"{number}. Explain your "
            f"practical experience with "
            f"{skill}."
        )

        number += 1

    for skill in candidate[
        "missing_skills"
    ]:

        questions.append(
            f"{number}. How would you "
            f"approach learning or "
            f"implementing {skill}?"
        )

        number += 1

    questions.append(
        f"{number}. Describe one challenging "
        "project you worked on and how "
        "you solved the problem."
    )

    number += 1

    questions.append(
        f"{number}. How do you test and "
        "debug your production code?"
    )

    return (
        f"INTERVIEW QUESTIONS FOR "
        f"{candidate_id}\n\n"
        +
        "\n".join(questions)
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

    for candidate in round_one:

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
            * 10
        )

        # Penalty for experience gap.

        deep_score -= (
            candidate[
                "experience_gap"
            ]
            * 5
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

        round_two.append(
            candidate
        )

    round_two.sort(
        key=lambda x:
            x["deep_analysis_score"],
        reverse=True
    )

    # --------------------------------------------------------
    # ROUND 3
    # --------------------------------------------------------

    for candidate in round_two:

        if (
            candidate[
                "qualification_status"
            ]
            ==
            "QUALIFIED"
            and
            candidate[
                "match_score"
            ] >= 70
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

    return round_two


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
            f"Recommendation: "
            f"{candidate['recommendation']}"
        )

        lines.append(
            "Strengths: "
            +
            (
                "; ".join(
                    candidate["strengths"]
                )
                or "None"
            )
        )

        lines.append(
            "Gaps: "
            +
            (
                "; ".join(
                    candidate["gaps"]
                )
                or "None"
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

            lines.append(
                f"{name}: new candidate"
            )

        elif old_position != new_position:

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

    if len(lines) == 4:

        lines.append(
            "No ranking positions changed."
        )

    lines.append("")

    lines.append(
        "Updated requirements:"
    )

    lines.append(
        "Must-have: "
        +
        (
            ", ".join(
                CURRENT_REQUIREMENTS[
                    "must_have"
                ]
            )
            or "None"
        )
    )

    lines.append(
        "Nice-to-have: "
        +
        (
            ", ".join(
                CURRENT_REQUIREMENTS[
                    "nice_to_have"
                ]
            )
            or "None"
        )
    )

    lines.append(
        "Minimum experience: "
        +
        str(
            CURRENT_REQUIREMENTS[
                "minimum_experience"
            ]
        )
        +
        " years"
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

    if not CURRENT_REQUIREMENTS:

        return (
            "Please perform a search first."
        )

    old_rankings = [
        dict(candidate)
        for candidate
        in CURRENT_RANKINGS
    ]

    new_requirements = extract_requirements(
        refinement
    )

    # Add mandatory requirements.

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

        if skill in CURRENT_REQUIREMENTS[
            "nice_to_have"
        ]:

            CURRENT_REQUIREMENTS[
                "nice_to_have"
            ].remove(
                skill
            )

    # Add preferred requirements.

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

    # Experience.

    if (
        new_requirements[
            "minimum_experience"
        ] > 0
    ):

        CURRENT_REQUIREMENTS[
            "minimum_experience"
        ] = new_requirements[
            "minimum_experience"
        ]

    # Re-rank.

    state = {

        "job_description":
            LAST_QUERY,

        "requirements":
            CURRENT_REQUIREMENTS,

        "candidates":
            CURRENT_RANKINGS,

        "rankings": [],

        "report": "",

        "conversation_history":
            CONVERSATION_HISTORY,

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

    return explain_ranking_changes(
        old_rankings,
        CURRENT_RANKINGS
    )


# ============================================================
# SIMPLE CONVERSATIONAL ROUTER
# ============================================================

def get_candidate_names(
    text: str
):

    names = []

    for candidate in CURRENT_RANKINGS:

        name = candidate[
            "candidate_name"
        ]

        if name.lower() in text.lower():

            names.append(name)

    return names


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
        "top 3" in query_lower
    ):

        names = [
            c["candidate_name"]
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
    # SCREENING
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
    # REFINEMENT
    # --------------------------------------------------------

    refinement_words = [
        "now require",
        "also require",
        "add ",
        "change requirement",
        "update requirement",
        "also need",
        "now prefer",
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