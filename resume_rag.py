"""
RAG Resume Indexing System

This script:
1. Reads PDF and TXT resumes from the resumes/ folder.
2. Extracts resume text.
3. Extracts candidate name, skills, experience and education.
4. Splits resumes into useful sections.
5. Creates embeddings using SentenceTransformers.
6. Stores embeddings and metadata in ChromaDB.

MCP test files beginning with 06_MCP_ are intentionally excluded
from the RAG candidate index.
"""

import os
import re

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

import chromadb
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

RESUME_FOLDER = "resumes"
CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "resume_profiles"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ============================================================
# SKILL DICTIONARY
# ============================================================

SKILL_DICTIONARY = [
    "python",
    "java",
    "javascript",
    "typescript",
    "react",
    "angular",
    "vue",
    "node",
    "node.js",
    "django",
    "flask",
    "fastapi",
    "spring",
    "spring boot",
    "sql",
    "mysql",
    "postgresql",
    "mongodb",
    "redis",
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "gcp",
    "linux",
    "jenkins",
    "ci/cd",
    "git",
    "html",
    "css",
    "rest",
    "rest api",
    "rest apis",
    "pandas",
    "numpy",
    "power bi",
    "tensorflow",
    "pytorch",
    "machine learning",
    "deep learning",
    "c++",
    "c#",
    ".net",
    "terraform",
]


# ============================================================
# TEXT EXTRACTION
# ============================================================

def extract_pdf_text(file_path):
    """
    Extract text from a PDF file.
    """

    text = ""

    document = pymupdf.open(file_path)

    for page in document:
        text += page.get_text()

    document.close()

    return text


def extract_txt_text(file_path):
    """
    Extract text from a TXT file.
    """

    encodings = [
        "utf-8",
        "utf-8-sig",
        "cp1252",
        "latin-1",
    ]

    for encoding in encodings:

        try:

            with open(
                file_path,
                "r",
                encoding=encoding
            ) as file:

                return file.read()

        except UnicodeDecodeError:
            continue

    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        f"Could not decode file: {file_path}"
    )


def extract_text(file_path):
    """
    Extract text depending on file type.
    """

    extension = os.path.splitext(
        file_path
    )[1].lower()

    if extension == ".pdf":
        return extract_pdf_text(file_path)

    if extension == ".txt":
        return extract_txt_text(file_path)

    return ""


# ============================================================
# CANDIDATE NAME
# ============================================================

def extract_candidate_name(text):
    """
    Extract candidate name.

    For normal resumes, the first non-empty line is used.
    """

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if not lines:
        return "Unknown Candidate"

    return lines[0]


# ============================================================
# SKILL EXTRACTION
# ============================================================

def extract_skills(text):
    """
    Extract known skills from resume text.
    """

    text_lower = text.lower()

    found_skills = []

    for skill in SKILL_DICTIONARY:

        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"

        if re.search(pattern, text_lower):

            if skill not in found_skills:
                found_skills.append(skill)

    return found_skills


# ============================================================
# EXPERIENCE EXTRACTION
# ============================================================

def extract_experience_years(text):
    """
    Extract approximate years of experience.
    """

    patterns = [

        # Experience: 3 years
        r"experience\s*:\s*(\d+(?:\.\d+)?)\s*years?",

        # 3 years of experience
        r"(\d+(?:\.\d+)?)\s*years?\s+of\s+experience",

        # 3 years experience
        r"(\d+(?:\.\d+)?)\s*years?\s+experience",

        # worked for 3 years
        r"worked\s+(?:for\s+)?(\d+(?:\.\d+)?)\s*years?",

        # 3+ years
        r"(\d+(?:\.\d+)?)\s*\+\s*years?",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:

            try:
                return float(match.group(1))
            except ValueError:
                pass

    return 0.0


# ============================================================
# EDUCATION EXTRACTION
# ============================================================

def extract_education(text):
    """
    Extract lines containing common education terms.
    """

    education_keywords = [
        "bachelor",
        "master",
        "degree",
        "b.tech",
        "m.tech",
        "bsc",
        "msc",
        "bca",
        "mca",
        "university",
        "college",
    ]

    found_education = []

    for line in text.splitlines():

        clean_line = line.strip()

        if not clean_line:
            continue

        line_lower = clean_line.lower()

        for keyword in education_keywords:

            if keyword in line_lower:

                if clean_line not in found_education:

                    found_education.append(
                        clean_line
                    )

                break

    return found_education


# ============================================================
# SECTION EXTRACTION
# ============================================================

def extract_sections(text):
    """
    Split resume text into meaningful sections.

    Returns a list of dictionaries:

    {
        "section": "Technical Skills",
        "text": "..."
    }
    """

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if not lines:
        return []

    section_names = [
        "professional summary",
        "summary",
        "technical skills",
        "skills",
        "key experience",
        "experience",
        "work experience",
        "education",
        "projects",
        "certifications",
        "achievements",
        "responsibilities",
    ]

    sections = []

    current_section = "Resume"
    current_lines = []

    for line in lines:

        line_lower = line.lower().strip()

        matched_section = None

        for section in section_names:

            if (
                line_lower == section
                or line_lower.startswith(section + ":")
            ):

                matched_section = section
                break

        if matched_section:

            if current_lines:

                sections.append(
                    {
                        "section": current_section,
                        "text": "\n".join(current_lines),
                    }
                )

            current_section = matched_section.title()

            current_lines = []

        else:

            current_lines.append(line)

    if current_lines:

        sections.append(
            {
                "section": current_section,
                "text": "\n".join(current_lines),
            }
        )

    return sections


# ============================================================
# CHROMADB
# ============================================================

def create_collection():

    print()
    print("Connecting to ChromaDB...")

    os.makedirs(
        CHROMA_PATH,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=CHROMA_PATH
    )

    try:

        client.delete_collection(
            COLLECTION_NAME
        )

        print("Old ChromaDB collection removed.")

    except Exception:

        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={
            "description": "RAG resume profiles"
        }
    )

    print(
        f"Created collection: {COLLECTION_NAME}"
    )

    return collection


# ============================================================
# INDEX RESUMES
# ============================================================

def index_resumes():

    print()
    print("=" * 60)
    print("       RAG RESUME INDEXING")
    print("=" * 60)

    # --------------------------------------------------------
    # Check resume folder
    # --------------------------------------------------------

    if not os.path.exists(RESUME_FOLDER):

        print()
        print(
            f"ERROR: Resume folder not found: "
            f"{RESUME_FOLDER}"
        )

        return

    # --------------------------------------------------------
    # Load embedding model
    # --------------------------------------------------------

    print()
    print("Loading embedding model...")

    model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    print("Embedding model loaded.")

    # --------------------------------------------------------
    # Create fresh ChromaDB collection
    # --------------------------------------------------------

    collection = create_collection()

    # --------------------------------------------------------
    # Get supported resumes
    #
    # MCP test files are excluded from candidate indexing.
    # They remain available to the MCP server.
    # --------------------------------------------------------

    filenames = sorted(
        filename
        for filename in os.listdir(RESUME_FOLDER)
        if filename.lower().endswith(
            (".pdf", ".txt")
        )
        and not filename.lower().startswith(
            "06_mcp_"
        )
    )

    print()
    print(
        f"Supported resume files found: "
        f"{len(filenames)}"
    )

    if not filenames:

        print("No PDF or TXT resumes found.")

        return

    # --------------------------------------------------------
    # Counters
    # --------------------------------------------------------

    resumes_processed = 0
    total_chunks = 0

    indexed_files = []

    # --------------------------------------------------------
    # Process each resume
    # --------------------------------------------------------

    for filename in filenames:

        print()
        print("-" * 60)
        print(
            f"Processing: {filename}"
        )

        resume_path = os.path.join(
            RESUME_FOLDER,
            filename
        )

        try:

            # ------------------------------------------------
            # Extract text
            # ------------------------------------------------

            text = extract_text(
                resume_path
            )

            if not text.strip():

                print(
                    "WARNING: No text extracted."
                )

                continue

            print(
                "Text extracted successfully."
            )

            # ------------------------------------------------
            # Candidate information
            # ------------------------------------------------

            candidate_name = (
                extract_candidate_name(text)
            )

            skills = extract_skills(text)

            experience_years = (
                extract_experience_years(text)
            )

            education = extract_education(text)

            print(
                f"Candidate: {candidate_name}"
            )

            print(
                f"Skills: {skills}"
            )

            print(
                f"Experience: {experience_years}"
            )

            print(
                f"Education: {education}"
            )

            # ------------------------------------------------
            # Extract sections
            # ------------------------------------------------

            chunks = extract_sections(text)

            print(
                f"Chunks found: {len(chunks)}"
            )

            if not chunks:

                print(
                    "WARNING: No sections found."
                )

                continue

            # ------------------------------------------------
            # Add chunks to ChromaDB
            # ------------------------------------------------

            added_for_resume = 0

            for index, chunk in enumerate(chunks):

                chunk_text = chunk["text"].strip()

                if not chunk_text:

                    continue

                chunk_id = (
                    f"{filename}_{index}"
                )

                embedding = model.encode(
                    chunk_text
                ).tolist()

                metadata = {
                    "candidate_name": candidate_name,
                    "section": chunk["section"],
                    "resume_path": resume_path,
                    "filename": filename,
                    "skills": ", ".join(skills),
                    "experience_years": str(
                        experience_years
                    ),
                    "education": ", ".join(
                        education
                    ),
                }

                collection.add(
                    ids=[chunk_id],
                    documents=[chunk_text],
                    embeddings=[embedding],
                    metadatas=[metadata],
                )

                added_for_resume += 1
                total_chunks += 1

            print(
                f"Chunks indexed: "
                f"{added_for_resume}"
            )

            if added_for_resume > 0:

                resumes_processed += 1

                indexed_files.append(
                    filename
                )

        except Exception as error:

            print()
            print(
                f"ERROR processing {filename}:"
            )

            print(error)

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print()
    print("=" * 60)
    print("INDEXING COMPLETED")
    print("=" * 60)

    print(
        f"Resumes processed: "
        f"{resumes_processed}"
    )

    print(
        f"Total chunks: "
        f"{total_chunks}"
    )

    print(
        f"ChromaDB collection: "
        f"{COLLECTION_NAME}"
    )

    print(
        f"ChromaDB path: "
        f"{CHROMA_PATH}"
    )

    print(
        f"Collection count: "
        f"{collection.count()}"
    )

    print()
    print("Indexed resume files:")

    for filename in indexed_files:

        print(
            f" - {filename}"
        )

    print()
    print("=" * 60)
    print("RAG SYSTEM READY")
    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    index_resumes()