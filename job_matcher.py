import os
import json
import time
import chromadb
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. Load embedding model
# ==========================================

model = SentenceTransformer("all-MiniLM-L6-v2")


# ==========================================
# 2. Connect to ChromaDB
# ==========================================

client = chromadb.PersistentClient(
    path="data/chroma_db"
)

collection = client.get_collection(
    name="resume_profiles"
)


# ==========================================
# 3. Folders
# ==========================================

job_folder = "job_descriptions"
results_folder = "results"

os.makedirs(
    results_folder,
    exist_ok=True
)


# ==========================================
# 4. Job configurations
# ==========================================

job_configs = {

    "job1_python_django.txt": {
        "skills": [
            "Python",
            "Django",
            "Django REST Framework",
            "PostgreSQL",
            "Redis"
        ],
        "experience": 2
    },

    "job2_java_spring.txt": {
        "skills": [
            "Java",
            "Spring Boot",
            "Spring MVC",
            "Hibernate",
            "MySQL"
        ],
        "experience": 2
    },

    "job3_data_analyst.txt": {
        "skills": [
            "Python",
            "SQL",
            "PostgreSQL",
            "Excel",
            "Pandas"
        ],
        "experience": 2
    },

    "job4_devops.txt": {
        "skills": [
            "AWS",
            "Docker",
            "Kubernetes",
            "Jenkins",
            "Linux"
        ],
        "experience": 2
    },

    "job5_full_stack.txt": {
        "skills": [
            "Python",
            "Django",
            "React",
            "JavaScript",
            "PostgreSQL"
        ],
        "experience": 2
    }
}


# ==========================================
# 5. Process each job description
# ==========================================

for job_filename, config in job_configs.items():

    print()
    print("========================================")
    print("Processing:", job_filename)
    print("========================================")


    # --------------------------------------
    # Read job description
    # --------------------------------------

    job_path = os.path.join(
        job_folder,
        job_filename
    )

    with open(
        job_path,
        "r",
        encoding="utf-8"
    ) as file:

        job_description = file.read()


    required_skills = config["skills"]

    required_experience = config["experience"]


    # --------------------------------------
    # Start latency timer
    # --------------------------------------

    start_time = time.perf_counter()


    # --------------------------------------
    # Create job embedding
    # --------------------------------------

    job_embedding = model.encode(
        job_description
    ).tolist()


    # --------------------------------------
    # Search ChromaDB
    # --------------------------------------

    results = collection.query(
        query_embeddings=[job_embedding],
        n_results=120
    )


    # --------------------------------------
    # Group chunks by candidate
    # --------------------------------------

    candidates = {}


    for i in range(
        len(results["documents"][0])
    ):

        metadata = results["metadatas"][0][i]

        candidate_name = (
            metadata["candidate_name"]
        )

        distance = (
            results["distances"][0][i]
        )

        document = (
            results["documents"][0][i]
        )


        # ----------------------------------
        # Create candidate
        # ----------------------------------

        if candidate_name not in candidates:

            candidates[candidate_name] = {

                "candidate_name":
                    candidate_name,

                "resume_path":
                    metadata["resume_path"],

                "best_distance":
                    distance,

                "skills":
                    metadata["skills"],

                "experience_years":
                    float(
                        metadata[
                            "experience_years"
                        ]
                    ),

                "sections": [],

                "excerpts": []
            }


        # ----------------------------------
        # Best semantic distance
        # ----------------------------------

        if (
            distance
            <
            candidates[
                candidate_name
            ]["best_distance"]
        ):

            candidates[
                candidate_name
            ]["best_distance"] = distance


        # ----------------------------------
        # Store section
        # ----------------------------------

        section = metadata["section"]

        if section not in candidates[
            candidate_name
        ]["sections"]:

            candidates[
                candidate_name
            ]["sections"].append(section)


        # ----------------------------------
        # Store excerpt
        # ----------------------------------

        candidates[
            candidate_name
        ]["excerpts"].append(document)


    # ======================================
    # Calculate scores
    # ======================================

    for candidate in candidates.values():

        # ----------------------------------
        # Semantic score
        # ----------------------------------

        distance = candidate[
            "best_distance"
        ]

        semantic_score = max(
            0,
            100 - (distance * 50)
        )


        # ----------------------------------
        # Skill matching
        # ----------------------------------

        candidate_skills = (
            candidate["skills"].lower()
        )

        matched_skills = []


        for skill in required_skills:

            if skill.lower() in candidate_skills:

                matched_skills.append(skill)


        skill_score = (
            len(matched_skills)
            /
            len(required_skills)
        ) * 100


        # ----------------------------------
        # Experience score
        # ----------------------------------

        experience = candidate[
            "experience_years"
        ]


        if experience >= required_experience:

            experience_score = 100

        else:

            experience_score = (
                experience
                /
                required_experience
            ) * 100


        # ----------------------------------
        # Missing skills
        # ----------------------------------

        missing_skills = []


        for skill in required_skills:

            if skill not in matched_skills:

                missing_skills.append(skill)


        # ----------------------------------
        # Must-have requirement
        # ----------------------------------

        must_have_pass = (
            len(missing_skills) == 0
            and
            experience >= required_experience
        )


        # ----------------------------------
        # Final score
        # ----------------------------------

        final_score = (

            semantic_score * 0.50

            +

            skill_score * 0.30

            +

            experience_score * 0.20
        )


        # ----------------------------------
        # Save scores
        # ----------------------------------

        candidate[
            "matched_skills"
        ] = matched_skills

        candidate[
            "missing_skills"
        ] = missing_skills

        candidate[
            "must_have_pass"
        ] = must_have_pass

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
            "match_score"
        ] = round(
            min(final_score, 100),
            2
        )


        # ----------------------------------
        # Generate reasoning
        # ----------------------------------

        if must_have_pass:

            reasoning = (
                "Strong match. Candidate meets "
                "all must-have requirements with "
                + str(experience)
                + " years of experience. "
                "Matched skills: "
                + ", ".join(matched_skills)
                + ". Relevant sections: "
                + ", ".join(
                    candidate["sections"]
                )
                + "."
            )

        else:

            reasoning = (
                "Partial match. Candidate has "
                + str(experience)
                + " years of experience and "
                "matches "
                + str(len(matched_skills))
                + " of "
                + str(len(required_skills))
                + " required skills. "
                "Missing skills: "
                + ", ".join(missing_skills)
                + ". Relevant sections: "
                + ", ".join(
                    candidate["sections"]
                )
                + "."
            )


        candidate[
            "reasoning"
        ] = reasoning


    # ======================================
    # Rank candidates
    # ======================================

    ranked_candidates = sorted(
        candidates.values(),
        key=lambda x: x["match_score"],
        reverse=True
    )


    # ======================================
    # Top 10
    # ======================================

    top_candidates = (
        ranked_candidates[:10]
    )


    # ======================================
    # Create JSON output
    # ======================================

    top_matches = []


    for candidate in top_candidates:

        top_matches.append({

            "candidate_name":
                candidate[
                    "candidate_name"
                ],

            "resume_path":
                candidate[
                    "resume_path"
                ],

            "match_score":
                candidate[
                    "match_score"
                ],

            "matched_skills":
                candidate[
                    "matched_skills"
                ],

            "relevant_excerpts":
                candidate[
                    "excerpts"
                ][:3],

            "reasoning":
                candidate[
                    "reasoning"
                ]
        })


    # ======================================
    # Calculate latency
    # ======================================

    end_time = time.perf_counter()

    latency_ms = (
        end_time - start_time
    ) * 1000


    # ======================================
    # Final JSON
    # ======================================

    final_output = {

        "job_description":
            job_description.strip(),

        "retrieval_latency_ms":
            round(
                latency_ms,
                2
            ),

        "top_matches":
            top_matches
    }


    # ======================================
    # Output filename
    # ======================================

    output_filename = (
        job_filename
        .replace(
            ".txt",
            "_results.json"
        )
    )


    output_path = os.path.join(
        results_folder,
        output_filename
    )


    # ======================================
    # Save JSON
    # ======================================

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_output,
            file,
            indent=2
        )


    # ======================================
    # Display summary
    # ======================================

    print()

    print(
        "Candidates found:",
        len(ranked_candidates)
    )

    print(
        "Top candidate:",
        top_candidates[0][
            "candidate_name"
        ]
    )

    print(
        "Top match score:",
        top_candidates[0][
            "match_score"
        ]
    )

    print(
        "Retrieval latency:",
        round(
            latency_ms,
            2
        ),
        "ms"
    )

    print(
        "Saved:",
        output_path
    )


print()
print("========================================")
print("ALL JOBS PROCESSED SUCCESSFULLY")
print("========================================")