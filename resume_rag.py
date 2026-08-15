import os
import re
import fitz
import chromadb
from sentence_transformers import SentenceTransformer


# ---------------------------------
# 1. Load embedding model
# ---------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")


# ---------------------------------
# 2. Connect to ChromaDB
# ---------------------------------

client = chromadb.PersistentClient(path="data/chroma_db")

# Delete old collection if it exists
try:
    client.delete_collection("resume_profiles")
except:
    pass

# Create a fresh collection
collection = client.create_collection(
    name="resume_profiles"
)

# ---------------------------------
# 3. Resume sections
# ---------------------------------

sections = [
    "Professional Summary",
    "Technical Skills",
    "Key Experience",
    "Education"
]


# ---------------------------------
# 4. Extract sections
# ---------------------------------

def extract_sections(text):

    chunks = []

    for i, section in enumerate(sections):

        start = text.find(section)

        if start == -1:
            continue

        if i + 1 < len(sections):

            end = text.find(sections[i + 1])

            if end == -1:
                end = len(text)

        else:
            end = len(text)

        section_text = text[start:end].strip()

        chunks.append({
            "section": section,
            "text": section_text
        })

    return chunks


# ---------------------------------
# 5. Extract skills
# ---------------------------------

def extract_skills(text):

    skills_list = [
        "Python",
        "Django",
        "Django REST Framework",
        "PostgreSQL",
        "Redis",
        "Git",
        "REST APIs",
        "Docker",
        "Flask",
        "FastAPI",
        "Celery",
        "Java",
        "JavaScript",
        "React",
        "AWS",
        "SQL",
        "MongoDB"
    ]

    found_skills = []

    for skill in skills_list:

        if skill.lower() in text.lower():
            found_skills.append(skill)

    return found_skills


# ---------------------------------
# 6. Extract experience years
# ---------------------------------

def extract_experience_years(text):

    pattern = r"(\d+(?:\.\d+)?)\s*\+?\s*years?"

    matches = re.findall(
        pattern,
        text.lower()
    )

    if matches:

        numbers = [
            float(value)
            for value in matches
        ]

        return max(numbers)

    return 0


# ---------------------------------
# 7. Extract education
# ---------------------------------

def extract_education(text):

    education_keywords = [
        "Bachelor",
        "B.Tech",
        "B.E",
        "BCA",
        "M.Tech",
        "MCA",
        "Master",
        "MBA",
        "Computer Science",
        "Information Technology"
    ]

    found_education = []

    for keyword in education_keywords:

        if keyword.lower() in text.lower():
            found_education.append(keyword)

    return found_education


# ---------------------------------
# 8. Process resumes
# ---------------------------------

resume_folder = "resumes"

for filename in os.listdir(resume_folder):

    if not filename.lower().endswith(".pdf"):
        continue

    resume_path = os.path.join(
        resume_folder,
        filename
    )

    print()
    print("Processing:", filename)

    # Open PDF
    pdf = fitz.open(resume_path)

    # Extract text
    text = ""

    for page in pdf:
        text += page.get_text()

    print("Text extracted successfully")


    # ---------------------------------
    # 9. Extract candidate information
    # ---------------------------------

    candidate_name = text.split("\n")[0].strip()

    skills = extract_skills(text)

    experience_years = extract_experience_years(text)

    education = extract_education(text)


    print("Candidate:", candidate_name)
    print("Skills:", skills)
    print("Experience:", experience_years)
    print("Education:", education)


    # ---------------------------------
    # 10. Create chunks
    # ---------------------------------

    chunks = extract_sections(text)

    print("Chunks found:", len(chunks))


    # ---------------------------------
    # 11. Store chunks
    # ---------------------------------

    for index, chunk in enumerate(chunks):

        chunk_id = f"{filename}_{index}"

        embedding = model.encode(
            chunk["text"]
        ).tolist()

        collection.add(
            ids=[chunk_id],
            documents=[chunk["text"]],
            embeddings=[embedding],
            metadatas=[{
                "candidate_name": candidate_name,
                "section": chunk["section"],
                "resume_path": resume_path,
                "skills": ", ".join(skills),
                "experience_years": str(experience_years),
                "education": ", ".join(education)
            }]
        )

        print(
            "Stored:",
            chunk["section"]
        )


print()
print("================================")
print("Resume processing completed!")
print("Total chunks:", collection.count())
print("================================")