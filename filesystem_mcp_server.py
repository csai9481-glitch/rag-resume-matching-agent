import os
import time
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from docx import Document
from PyPDF2 import PdfReader

from mcp.server import MCPServer


# ============================================================
# MCP SERVER
# ============================================================

mcp = MCPServer(
    "Filesystem MCP Server",
    version="1.0.0",
    instructions=(
        "Filesystem tools and resources for the RAG Resume Matching Agent. "
        "Supports resume discovery, reading, searching, writing, "
        "batch processing, directory monitoring, and MCP resources."
    )
)


# ============================================================
# HELPER FUNCTION
# ============================================================

def read_file_internal(filepath: str) -> dict:
    """
    Internal helper used by multiple MCP tools and resources.
    """

    try:

        if not os.path.isfile(filepath):
            return {
                "success": False,
                "error": f"File not found: {filepath}"
            }

        if filepath.lower().endswith(".txt"):

            with open(filepath, "r", encoding="utf-8") as file:
                content = file.read()

        elif filepath.lower().endswith(".docx"):

            doc = Document(filepath)

            content = "\n".join(
                paragraph.text
                for paragraph in doc.paragraphs
            )

        elif filepath.lower().endswith(".pdf"):

            reader = PdfReader(filepath)

            pages = []

            for page in reader.pages:

                text = page.extract_text()

                if text:
                    pages.append(text)

            content = "\n".join(pages)

        else:

            return {
                "success": False,
                "error": (
                    "Unsupported file type. "
                    "Supported types: TXT, DOCX, PDF."
                )
            }

        return {
            "success": True,
            "content": content
        }

    except Exception as e:

        return {
            "success": False,
            "error": str(e)
        }


# ============================================================
# TOOL 1 — LIST FILES
# ============================================================

@mcp.tool()
def list_files(directory: str) -> list:
    """
    List files in a directory with their names and sizes.
    """

    try:

        if not os.path.isdir(directory):

            return [{
                "success": False,
                "error": f"Directory not found: {directory}"
            }]

        files = []

        for entry in os.scandir(directory):

            if entry.is_file():

                files.append({
                    "name": entry.name,
                    "size": entry.stat().st_size
                })

        return files

    except Exception as e:

        return [{
            "success": False,
            "error": str(e)
        }]


# ============================================================
# TOOL 2 — READ FILE
# ============================================================

@mcp.tool()
def read_file(filepath: str) -> dict:
    """
    Read TXT, DOCX, or PDF files and return extracted text.
    """

    return read_file_internal(filepath)


# ============================================================
# TOOL 3 — SEARCH INSIDE FILE
# ============================================================

@mcp.tool()
def search_in_file(filepath: str, keyword: str) -> dict:
    """
    Search for a keyword inside a TXT, DOCX, or PDF file.
    """

    result = read_file_internal(filepath)

    if not result.get("success"):
        return result

    matches = []

    lines = result["content"].splitlines()

    for line in lines:

        if keyword.lower() in line.lower():
            matches.append(line)

    return {
        "success": True,
        "filepath": filepath,
        "keyword": keyword,
        "matches": matches,
        "match_count": len(matches)
    }


# ============================================================
# TOOL 4 — WRITE FILE
# ============================================================

@mcp.tool()
def write_file(filepath: str, content: str) -> dict:
    """
    Write text content to a file.
    """

    try:

        parent_directory = os.path.dirname(filepath)

        if parent_directory:
            os.makedirs(parent_directory, exist_ok=True)

        with open(filepath, "w", encoding="utf-8") as file:
            file.write(content)

        return {
            "success": True,
            "message": "File written successfully",
            "filepath": filepath
        }

    except Exception as e:

        return {
            "success": False,
            "error": str(e)
        }


# ============================================================
# TOOL 5 — BATCH PROCESS
# ============================================================

@mcp.tool()
def batch_process(
    directory: str,
    max_workers: int = 4
) -> dict:
    """
    Process multiple resume files efficiently.
    """

    supported_extensions = {
        ".pdf",
        ".docx",
        ".txt"
    }

    try:

        if not os.path.isdir(directory):

            return {
                "success": False,
                "error": f"Directory not found: {directory}"
            }

        filepaths = []

        for entry in os.scandir(directory):

            if (
                entry.is_file()
                and os.path.splitext(entry.name)[1].lower()
                in supported_extensions
            ):
                filepaths.append(entry.path)

        if not filepaths:

            return {
                "success": True,
                "directory": directory,
                "total_files": 0,
                "processed_count": 0,
                "failed_count": 0,
                "files": []
            }

        results = []

        worker_count = max(
            1,
            min(max_workers, len(filepaths))
        )

        with ThreadPoolExecutor(
            max_workers=worker_count
        ) as executor:

            future_map = {
                executor.submit(
                    read_file_internal,
                    filepath
                ): filepath
                for filepath in filepaths
            }

            for future in as_completed(future_map):

                filepath = future_map[future]

                try:

                    result = future.result()

                    results.append({
                        "filename": os.path.basename(filepath),
                        "filepath": filepath,
                        "success": result.get(
                            "success",
                            False
                        ),
                        "content": result.get(
                            "content",
                            ""
                        ),
                        "error": result.get("error")
                    })

                except Exception as e:

                    results.append({
                        "filename": os.path.basename(filepath),
                        "filepath": filepath,
                        "success": False,
                        "content": "",
                        "error": str(e)
                    })

        successful = sum(
            1
            for item in results
            if item["success"]
        )

        failed = len(results) - successful

        return {
            "success": True,
            "directory": directory,
            "total_files": len(results),
            "processed_count": successful,
            "failed_count": failed,
            "files": results
        }

    except Exception as e:

        return {
            "success": False,
            "error": str(e)
        }


# ============================================================
# TOOL 6 — WATCH DIRECTORY
# ============================================================

@mcp.tool()
def watch_directory(
    directory: str,
    duration_seconds: int = 10,
    interval_seconds: int = 1
) -> dict:
    """
    Monitor a directory for newly added files.
    """

    supported_extensions = {
        ".pdf",
        ".docx",
        ".txt"
    }

    try:

        if not os.path.isdir(directory):

            return {
                "success": False,
                "error": f"Directory not found: {directory}"
            }

        duration_seconds = max(
            1,
            min(duration_seconds, 60)
        )

        interval_seconds = max(
            1,
            min(interval_seconds, 10)
        )

        def get_files():

            return {
                entry.name
                for entry in os.scandir(directory)
                if (
                    entry.is_file()
                    and os.path.splitext(entry.name)[1].lower()
                    in supported_extensions
                )
            }

        initial_files = get_files()

        detected_files = set()

        start_time = time.time()

        while (
            time.time() - start_time
            < duration_seconds
        ):

            time.sleep(interval_seconds)

            current_files = get_files()

            new_files = current_files - initial_files

            detected_files.update(new_files)

            initial_files = current_files

        return {
            "success": True,
            "directory": directory,
            "monitor_duration_seconds": duration_seconds,
            "new_files": sorted(detected_files),
            "new_file_count": len(detected_files)
        }

    except Exception as e:

        return {
            "success": False,
            "error": str(e)
        }


# ============================================================
# MCP RESOURCE 1 — RESUME LIST
# ============================================================

@mcp.resource(
    "resumes://list",
    mime_type="application/json"
)
def resume_list_resource() -> str:
    """
    MCP resource containing the list of available resumes.
    """

    directory = "resumes"

    supported_extensions = {
        ".pdf",
        ".docx",
        ".txt"
    }

    try:

        if not os.path.isdir(directory):

            return json.dumps({
                "success": False,
                "error": f"Directory not found: {directory}"
            }, indent=2)

        resumes = []

        for entry in os.scandir(directory):

            if (
                entry.is_file()
                and os.path.splitext(entry.name)[1].lower()
                in supported_extensions
            ):

                resumes.append({
                    "filename": entry.name,
                    "size": entry.stat().st_size
                })

        resumes.sort(
            key=lambda item: item["filename"]
        )

        return json.dumps({
            "success": True,
            "directory": directory,
            "count": len(resumes),
            "resumes": resumes
        }, indent=2)

    except Exception as e:

        return json.dumps({
            "success": False,
            "error": str(e)
        }, indent=2)


# ============================================================
# MCP RESOURCE 2 — INDIVIDUAL RESUME
# ============================================================

@mcp.resource(
    "resume://{filename}",
    mime_type="text/plain"
)
def resume_resource(filename: str) -> str:
    """
    MCP resource containing the extracted text
    of an individual resume.
    """

    # Prevent directory traversal.
    safe_filename = os.path.basename(filename)

    filepath = os.path.join(
        "resumes",
        safe_filename
    )

    result = read_file_internal(filepath)

    if not result.get("success"):

        return (
            "ERROR: "
            + result.get(
                "error",
                "Unable to read resume"
            )
        )

    return result["content"]


# ============================================================
# SERVER ENTRY POINT
# ============================================================

if __name__ == "__main__":

    mcp.run()