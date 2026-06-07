"""
MCP Filesystem Server
=====================
MCP server exposing local file system tools and resources for resumes and job descriptions.
Implements standard JSON-RPC 2.0 via FastMCP.
"""

import os
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

from mcp.server.fastmcp import FastMCP
import file_tools
from config import RESUMES_DIR, JD_DIR

# Initialize the FastMCP server
mcp = FastMCP("Resume Filesystem Server")


# ── MCP Resources ────────────────────────────────────────────────────────


@mcp.resource("resumes://list")
def list_resumes_resource() -> str:
    """List all resumes in the system as a JSON string."""
    try:
        resumes = file_tools.list_resumes()
        return json.dumps(resumes, indent=2)
    except Exception as e:
        return json.dumps({"error": f"Failed to list resumes: {str(e)}"})


@mcp.resource("resumes://{resume_id}")
def read_resume_resource(resume_id: str) -> str:
    """Read and extract text from a specific resume by ID (txt, pdf, docx)."""
    try:
        return file_tools.read_resume(resume_id)
    except FileNotFoundError:
        return f"Error: Resume with ID '{resume_id}' not found."
    except Exception as e:
        return f"Error reading resume '{resume_id}': {str(e)}"


@mcp.resource("jobdescriptions://list")
def list_jds_resource() -> str:
    """List all job descriptions in the system as a JSON string."""
    try:
        jds = file_tools.list_job_descriptions()
        return json.dumps(jds, indent=2)
    except Exception as e:
        return json.dumps({"error": f"Failed to list job descriptions: {str(e)}"})


@mcp.resource("jobdescriptions://{jd_id}")
def read_jd_resource(jd_id: str) -> str:
    """Read and extract text from a specific job description by ID (txt, pdf, docx)."""
    try:
        return file_tools.read_job_description(jd_id)
    except FileNotFoundError:
        return f"Error: Job description with ID '{jd_id}' not found."
    except Exception as e:
        return f"Error reading job description '{jd_id}': {str(e)}"


# ── MCP Tools ────────────────────────────────────────────────────────────


@mcp.tool()
def list_resumes() -> list[dict]:
    """
    List all resumes in the data/resumes directory.
    Returns:
        List of dictionaries containing 'id', 'filename', and 'path' for each resume.
    """
    try:
        return file_tools.list_resumes()
    except Exception as e:
        raise RuntimeError(f"Failed to list resumes: {str(e)}")


@mcp.tool()
def list_job_descriptions() -> list[dict]:
    """
    List all job descriptions in the data/job_descriptions directory.
    Returns:
        List of dictionaries containing 'id', 'filename', and 'path'.
    """
    try:
        return file_tools.list_job_descriptions()
    except Exception as e:
        raise RuntimeError(f"Failed to list job descriptions: {str(e)}")


@mcp.tool()
def read_file(filepath: str) -> str:
    """
    Read and return the raw content of a text file.
    Args:
        filepath: Absolute or relative path to the file.
    """
    try:
        return file_tools.read_file(filepath)
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {filepath}")
    except Exception as e:
        raise RuntimeError(f"Failed to read file '{filepath}': {str(e)}")


@mcp.tool()
def read_resume(resume_id: str) -> str:
    """
    Extract text content from a resume by its ID (supporting txt, pdf, docx).
    Args:
        resume_id: The ID (filename stem) of the resume.
    """
    try:
        return file_tools.read_resume(resume_id)
    except FileNotFoundError:
        raise FileNotFoundError(f"Resume not found: {resume_id}")
    except Exception as e:
        raise RuntimeError(f"Failed to read resume '{resume_id}': {str(e)}")


@mcp.tool()
def read_job_description(jd_id: str) -> str:
    """
    Extract text content from a job description by its ID (supporting txt, pdf, docx).
    Args:
        jd_id: The ID (filename stem) of the job description.
    """
    try:
        return file_tools.read_job_description(jd_id)
    except FileNotFoundError:
        raise FileNotFoundError(f"Job description not found: {jd_id}")
    except Exception as e:
        raise RuntimeError(f"Failed to read job description '{jd_id}': {str(e)}")


@mcp.tool()
def watch_directory(directory_path: str) -> list[str]:
    """
    Monitor a directory for new or modified files.
    Compares current contents with previously saved state file (.mcp_watch_state.json)
    and returns absolute paths of any new or modified files.
    Args:
        directory_path: Absolute or relative path to the directory.
    """
    dir_path = Path(directory_path).resolve()
    if not dir_path.exists():
        raise FileNotFoundError(f"Directory does not exist: {directory_path}")
    if not dir_path.is_dir():
        raise ValueError(f"Path is not a directory: {directory_path}")

    state_file = dir_path / ".mcp_watch_state.json"
    
    # Load previous state
    prev_state = {}
    if state_file.exists():
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                prev_state = json.load(f)
        except Exception:
            pass  # Fall back to empty state on read error
            
    # Scan directory
    current_state = {}
    new_or_modified = []
    
    # We want to scan for standard file patterns
    for f in dir_path.iterdir():
        if f.is_file() and not f.name.startswith("."):
            mtime = f.stat().st_mtime
            current_state[str(f)] = mtime
            
            # Compare state
            if str(f) not in prev_state:
                new_or_modified.append(str(f))
            elif prev_state[str(f)] < mtime:
                new_or_modified.append(str(f))
                
    # Save updated state
    try:
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(current_state, f)
    except Exception:
        pass  # Non-fatal if state cannot be saved
        
    return new_or_modified


@mcp.tool()
def batch_process(filepaths: list[str]) -> dict[str, str]:
    """
    Concurrently extract and parse text from multiple files (txt, pdf, docx).
    Args:
        filepaths: List of file paths to process.
    Returns:
        Dictionary mapping each filepath to its extracted text content or error message.
    """
    results = {}
    
    def process_single(fp: str) -> tuple[str, str]:
        path = Path(fp).resolve()
        try:
            if not path.exists():
                return fp, f"Error: File '{fp}' does not exist"
            content = file_tools._extract_text(path)
            return fp, content
        except Exception as e:
            return fp, f"Error: {str(e)}"
            
    # Process files concurrently with a thread pool
    max_workers = min(len(filepaths), 8) if filepaths else 1
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_single, fp) for fp in filepaths]
        for fut in futures:
            fp, content = fut.result()
            results[fp] = content
            
    return results


if __name__ == "__main__":
    # Run the server using stdio transport
    mcp.run(transport="stdio")
