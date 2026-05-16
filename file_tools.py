"""
Milestone 1 — File System Tools
================================
Tools for reading, listing, and parsing resume & job description files.
"""

import os
import re
from pathlib import Path
from typing import Optional

from config import RESUMES_DIR, JD_DIR


# ── File System Operations ──────────────────────────────────────────────


def list_resumes() -> list[dict]:
    """
    List all resume files in the data/resumes directory.
    Returns list of dicts with id, filename, and path.
    """
    resumes = []
    if not RESUMES_DIR.exists():
        return resumes

    for f in sorted(RESUMES_DIR.iterdir()):
        if f.suffix in (".txt", ".pdf", ".docx"):
            resumes.append(
                {
                    "id": f.stem,
                    "filename": f.name,
                    "path": str(f),
                }
            )
    return resumes


def list_job_descriptions() -> list[dict]:
    """
    List all job description files in the data/job_descriptions directory.
    """
    jds = []
    if not JD_DIR.exists():
        return jds

    for f in sorted(JD_DIR.iterdir()):
        if f.suffix in (".txt", ".pdf", ".docx"):
            jds.append(
                {
                    "id": f.stem,
                    "filename": f.name,
                    "path": str(f),
                }
            )
    return jds


def read_file(filepath: str) -> str:
    """Read and return the content of a text file."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    return path.read_text(encoding="utf-8")


def read_resume(resume_id: str) -> str:
    """Read a resume by its ID (stem name)."""
    for ext in (".txt", ".pdf", ".docx"):
        path = RESUMES_DIR / f"{resume_id}{ext}"
        if path.exists():
            return _extract_text(path)
    raise FileNotFoundError(f"Resume not found: {resume_id}")


def read_job_description(jd_id: str) -> str:
    """Read a job description by its ID (stem name)."""
    for ext in (".txt", ".pdf", ".docx"):
        path = JD_DIR / f"{jd_id}{ext}"
        if path.exists():
            return _extract_text(path)
    raise FileNotFoundError(f"Job description not found: {jd_id}")


# ── Text Extraction ─────────────────────────────────────────────────────


def _extract_text(path: Path) -> str:
    """Extract text from .txt, .pdf, or .docx files."""
    suffix = path.suffix.lower()

    if suffix == ".txt":
        return path.read_text(encoding="utf-8")

    elif suffix == ".pdf":
        try:
            import fitz  # PyMuPDF

            doc = fitz.open(str(path))
            text = "\n".join(page.get_text() for page in doc)
            doc.close()
            return text
        except ImportError:
            raise ImportError("PyMuPDF is required for PDF support. pip install PyMuPDF")

    elif suffix == ".docx":
        try:
            from docx import Document

            doc = Document(str(path))
            return "\n".join(para.text for para in doc.paragraphs)
        except ImportError:
            raise ImportError(
                "python-docx is required for DOCX support. pip install python-docx"
            )

    else:
        raise ValueError(f"Unsupported file type: {suffix}")


# ── Resume Parsing ──────────────────────────────────────────────────────


def parse_resume_sections(text: str) -> dict:
    """
    Parse a resume text into sections based on common headings.
    Returns dict with keys like 'summary', 'skills', 'experience', 'education'.
    """
    # Common section heading patterns
    section_patterns = [
        (r"(?i)professional\s+summary|summary|profile|objective", "summary"),
        (r"(?i)technical\s+skills|skills|competencies|expertise", "skills"),
        (
            r"(?i)work\s+experience|experience|employment|professional\s+experience",
            "experience",
        ),
        (r"(?i)education|academic|qualification", "education"),
        (r"(?i)certifications?|certificates?|credentials", "certifications"),
        (r"(?i)projects?|portfolio", "projects"),
    ]

    lines = text.split("\n")
    sections: dict[str, list[str]] = {"header": []}
    current_section = "header"

    for line in lines:
        stripped = line.strip().rstrip("-=")
        matched = False
        for pattern, section_name in section_patterns:
            if re.match(pattern, stripped.strip()):
                current_section = section_name
                sections.setdefault(current_section, [])
                matched = True
                break
        if not matched:
            sections.setdefault(current_section, [])
            sections[current_section].append(line)

    # Join lines in each section
    return {k: "\n".join(v).strip() for k, v in sections.items() if v}


def extract_candidate_name(text: str) -> str:
    """Extract candidate name from the first few lines of a resume."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    for line in lines[:5]:
        # Look for "RESUME — Name" pattern
        match = re.match(r"(?:RESUME|CV)\s*[—–-]\s*(.+)", line, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        # Look for name-like patterns (capitalized words, no special chars)
        if re.match(r"^[A-Z][a-z]+ [A-Z][a-z]+", line) and len(line.split()) <= 4:
            return line
    return "Unknown Candidate"


def get_all_resumes_with_content() -> list[dict]:
    """Load all resumes with their parsed content."""
    results = []
    for resume_info in list_resumes():
        try:
            content = read_file(resume_info["path"])
            name = extract_candidate_name(content)
            sections = parse_resume_sections(content)
            results.append(
                {
                    "id": resume_info["id"],
                    "filename": resume_info["filename"],
                    "path": resume_info["path"],
                    "name": name,
                    "content": content,
                    "sections": sections,
                }
            )
        except Exception as e:
            print(f"Error reading {resume_info['filename']}: {e}")
    return results
