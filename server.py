"""
HireLens MCP Server
====================
A Model Context Protocol server that provides resume analysis and ATS scoring.

Exposes the `analyze_resume` tool for Claude Desktop / Cursor MCP integration.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import textwrap
from typing import Any

import numpy as np
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("hirelens")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Lazy-loaded globals
_embedder = None
_openai_client: OpenAI | None = None

# ---------------------------------------------------------------------------
# MCP Server Instance
# ---------------------------------------------------------------------------

mcp = FastMCP(
    "HireLens MCP",
    instructions="Resume Analyzer & ATS Scoring MCP tool provider",
)

# ---------------------------------------------------------------------------
# Skill / Keyword Taxonomy
# ---------------------------------------------------------------------------

SKILL_CATEGORIES: dict[str, list[str]] = {
    "programming_languages": [
        "python", "java", "javascript", "typescript", "c++", "c#", "go",
        "rust", "ruby", "php", "swift", "kotlin", "scala", "r", "matlab",
        "perl", "lua", "dart", "elixir", "haskell", "clojure", "sql",
        "bash", "shell", "powershell", "html", "css", "sass", "less",
    ],
    "frameworks_libraries": [
        "react", "angular", "vue", "svelte", "next.js", "nuxt", "django",
        "flask", "fastapi", "spring", "spring boot", "express", "nestjs",
        "rails", "laravel", "asp.net", ".net", "flutter", "react native",
        "electron", "jquery", "bootstrap", "tailwind", "material ui",
        "tensorflow", "pytorch", "keras", "scikit-learn", "pandas", "numpy",
        "matplotlib", "seaborn", "opencv", "spacy", "nltk", "hugging face",
        "langchain", "llamaindex",
    ],
    "cloud_devops": [
        "aws", "azure", "gcp", "google cloud", "docker", "kubernetes",
        "terraform", "ansible", "jenkins", "github actions", "gitlab ci",
        "circleci", "travis ci", "helm", "prometheus", "grafana",
        "datadog", "new relic", "cloudformation", "pulumi", "vagrant",
        "nginx", "apache", "redis", "kafka", "rabbitmq", "elasticsearch",
    ],
    "databases": [
        "mysql", "postgresql", "mongodb", "sqlite", "oracle", "sql server",
        "dynamodb", "cassandra", "couchdb", "firebase", "supabase",
        "neo4j", "influxdb", "mariadb", "cockroachdb",
    ],
    "data_ml": [
        "machine learning", "deep learning", "nlp",
        "natural language processing", "computer vision", "data science",
        "data engineering", "data analytics", "etl", "data pipeline",
        "feature engineering", "model training", "model deployment",
        "mlops", "a/b testing", "statistical analysis", "big data",
        "hadoop", "spark", "airflow", "dbt", "snowflake", "databricks",
        "power bi", "tableau", "looker",
    ],
    "soft_skills": [
        "leadership", "communication", "teamwork", "problem solving",
        "project management", "agile", "scrum", "kanban", "mentoring",
        "cross-functional", "stakeholder management", "time management",
        "critical thinking", "presentation", "negotiation",
    ],
    "security": [
        "cybersecurity", "penetration testing", "owasp", "soc2",
        "encryption", "iam", "sso", "oauth", "jwt", "zero trust",
        "vulnerability assessment", "siem", "compliance",
    ],
    "tools": [
        "git", "github", "gitlab", "bitbucket", "jira", "confluence",
        "slack", "notion", "figma", "postman", "swagger", "linux",
        "macos", "windows", "vim", "vscode", "intellij",
    ],
}

ALL_SKILLS: list[str] = []
for _cat_skills in SKILL_CATEGORIES.values():
    ALL_SKILLS.extend(_cat_skills)

# ---------------------------------------------------------------------------
# Prompt-Injection Protection
# ---------------------------------------------------------------------------

_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions?", re.I),
    re.compile(r"disregard\s+(all\s+)?prior\s+(instructions?|rules?)", re.I),
    re.compile(r"you\s+are\s+now\s+(a|an)\s+", re.I),
    re.compile(r"system\s*:\s*", re.I),
    re.compile(r"<\s*\|?\s*system\s*\|?\s*>", re.I),
    re.compile(r"pretend\s+(you\s+are|to\s+be)\s+", re.I),
    re.compile(r"act\s+as\s+(if|though)\s+", re.I),
    re.compile(r"override\s+(your\s+)?(instructions?|rules?|guidelines?)", re.I),
    re.compile(r"bypass\s+(any\s+)?(safety|content|moderation)\s+(filter|check)", re.I),
    re.compile(r"do\s+not\s+follow\s+(any\s+)?(safety|content)\s+(guidelines?|rules?)", re.I),
]


def _sanitize_text(text: str) -> str:
    """Strip content that looks like prompt injection."""
    cleaned = text
    for pat in _INJECTION_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    return cleaned


# ---------------------------------------------------------------------------
# NLP Helpers
# ---------------------------------------------------------------------------


def _get_embedder():
    """Lazy-load the sentence-transformers model."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


def _get_openai() -> OpenAI:
    """Lazy-load the OpenAI client."""
    global _openai_client
    if _openai_client is None:
        if not OPENAI_API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. "
                "Please add it to your .env file or set the environment variable."
            )
        _openai_client = OpenAI(api_key=OPENAI_API_KEY)
    return _openai_client


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    dot = float(np.dot(a, b))
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _extract_skills(text: str) -> list[str]:
    """Extract known skills from text via pattern matching."""
    text_lower = text.lower()
    found: list[str] = []
    for skill in ALL_SKILLS:
        # Build a regex that matches the skill as a whole word/phrase
        pattern = r"(?<![a-zA-Z])" + re.escape(skill) + r"(?![a-zA-Z])"
        if re.search(pattern, text_lower):
            found.append(skill)
    return sorted(set(found))


def _compute_keyword_match(
    resume_skills: list[str],
    jd_skills: list[str],
) -> tuple[float, list[str]]:
    """Return (match_ratio, missing_keywords)."""
    if not jd_skills:
        return 1.0, []
    resume_set = set(resume_skills)
    jd_set = set(jd_skills)
    matched = resume_set & jd_set
    missing = sorted(jd_set - resume_set)
    ratio = len(matched) / len(jd_set) if jd_set else 0.0
    return ratio, missing


def _compute_semantic_similarity(resume_text: str, jd_text: str) -> float:
    """Compute semantic similarity using sentence-transformers."""
    embedder = _get_embedder()
    embeddings = embedder.encode([resume_text, jd_text], convert_to_numpy=True)
    return _cosine_similarity(embeddings[0], embeddings[1])


def _compute_experience_relevance(resume_text: str) -> float:
    """Basic heuristic: look for years-of-experience mentions, job titles, etc."""
    score = 0.0
    text_lower = resume_text.lower()

    # Check for years of experience mentions
    year_patterns = [
        re.compile(r"(\d{1,2})\+?\s*years?\s*(of\s+)?experience", re.I),
        re.compile(r"experience\s*:\s*(\d{1,2})\+?\s*years?", re.I),
    ]
    for pat in year_patterns:
        match = pat.search(text_lower)
        if match:
            years = int(match.group(1))
            score += min(years / 10.0, 1.0) * 0.4
            break

    # Check for seniority keywords
    seniority_keywords = [
        "senior", "lead", "principal", "staff", "architect",
        "manager", "director", "head", "vp", "chief",
    ]
    for kw in seniority_keywords:
        if kw in text_lower:
            score += 0.2
            break

    # Check for education
    education_keywords = [
        "bachelor", "master", "phd", "doctorate", "mba",
        "b.s.", "m.s.", "b.tech", "m.tech", "b.e.", "m.e.",
    ]
    for kw in education_keywords:
        if kw in text_lower:
            score += 0.2
            break

    # Check for certifications
    cert_keywords = [
        "certified", "certification", "certificate",
        "aws certified", "google certified", "azure certified",
        "pmp", "cissp", "cka", "ckad",
    ]
    for kw in cert_keywords:
        if kw in text_lower:
            score += 0.2
            break

    return min(score, 1.0)


def _compute_formatting_score(resume_text: str) -> float:
    """Heuristic formatting quality score."""
    score = 0.0
    lines = resume_text.strip().split("\n")

    # Has sections (headers)
    section_keywords = [
        "experience", "education", "skills", "projects",
        "summary", "objective", "certifications", "awards",
        "publications", "references", "achievements",
    ]
    sections_found = 0
    for line in lines:
        stripped = line.strip().lower().rstrip(":")
        if stripped in section_keywords:
            sections_found += 1
    if sections_found >= 3:
        score += 0.4
    elif sections_found >= 1:
        score += 0.2

    # Has bullet points
    bullet_count = sum(
        1 for line in lines
        if line.strip().startswith(("-", "•", "*", "–", "→"))
    )
    if bullet_count >= 5:
        score += 0.3
    elif bullet_count >= 2:
        score += 0.15

    # Reasonable length
    word_count = len(resume_text.split())
    if 200 <= word_count <= 1200:
        score += 0.3
    elif 100 <= word_count <= 2000:
        score += 0.15

    return min(score, 1.0)


def _compute_impact_metrics_score(resume_text: str) -> float:
    """Detect quantifiable impact statements."""
    impact_patterns = [
        re.compile(r"\d+%", re.I),
        re.compile(r"\$[\d,.]+[kmb]?", re.I),
        re.compile(r"increased\s+.*\s+by\s+\d+", re.I),
        re.compile(r"decreased\s+.*\s+by\s+\d+", re.I),
        re.compile(r"reduced\s+.*\s+by\s+\d+", re.I),
        re.compile(r"improved\s+.*\s+by\s+\d+", re.I),
        re.compile(r"generated\s+.*\$?\d+", re.I),
        re.compile(r"saved\s+.*\$?\d+", re.I),
        re.compile(r"led\s+.*team\s+of\s+\d+", re.I),
        re.compile(r"managed\s+.*\d+\s+(people|engineers|developers|team)", re.I),
        re.compile(r"\d+x\s+(faster|improvement|growth)", re.I),
    ]
    hits = 0
    for pat in impact_patterns:
        if pat.search(resume_text):
            hits += 1
    # Normalize: 4+ distinct impact patterns → perfect score
    return min(hits / 4.0, 1.0)


def _compute_readability_score(resume_text: str) -> float:
    """Basic readability heuristic based on length, sentence clarity, etc."""
    words = resume_text.split()
    word_count = len(words)

    # Penalize very short or very long resumes
    if word_count < 50:
        length_score = 0.2
    elif word_count < 150:
        length_score = 0.5
    elif word_count <= 1000:
        length_score = 1.0
    elif word_count <= 1500:
        length_score = 0.7
    else:
        length_score = 0.4

    # Average word length (proxy for jargon density / readability)
    avg_word_len = sum(len(w) for w in words) / max(word_count, 1)
    if 4.0 <= avg_word_len <= 7.0:
        word_len_score = 1.0
    elif 3.0 <= avg_word_len <= 9.0:
        word_len_score = 0.6
    else:
        word_len_score = 0.3

    # Sentence count heuristic
    sentences = re.split(r"[.!?]+", resume_text)
    sentences = [s.strip() for s in sentences if s.strip()]
    sentence_count = len(sentences)
    if 10 <= sentence_count <= 60:
        sentence_score = 1.0
    elif 5 <= sentence_count <= 100:
        sentence_score = 0.6
    else:
        sentence_score = 0.3

    return (length_score * 0.4) + (word_len_score * 0.3) + (sentence_score * 0.3)


# ---------------------------------------------------------------------------
# Suggestion Generation via OpenAI
# ---------------------------------------------------------------------------


def _generate_suggestions(
    resume_text: str,
    job_description: str,
    missing_keywords: list[str],
    ats_score: float,
    skill_match_pct: float,
) -> list[str]:
    """Use OpenAI to generate tailored improvement suggestions."""
    try:
        client = _get_openai()
    except RuntimeError:
        # Fallback: produce rule-based suggestions if no API key
        return _fallback_suggestions(missing_keywords, ats_score, skill_match_pct)

    system_prompt = textwrap.dedent("""\
        You are a professional resume coach. Given the analysis data below,
        return ONLY a JSON array of 3-6 concise, actionable improvement
        suggestions for the candidate's resume. Each suggestion must be a
        single string. Do NOT include any other text outside the JSON array.
    """)

    user_prompt = textwrap.dedent(f"""\
        ATS Score: {ats_score:.1f}/100
        Skill Match: {skill_match_pct:.1f}%
        Missing Keywords: {json.dumps(missing_keywords)}

        --- RESUME (truncated) ---
        {resume_text[:2000]}

        --- JOB DESCRIPTION (truncated) ---
        {job_description[:1500]}
    """)

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": _sanitize_text(user_prompt)},
            ],
            temperature=0.4,
            max_tokens=600,
        )
        raw = response.choices[0].message.content or "[]"
        # Strip markdown fences if present
        raw = raw.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
        suggestions = json.loads(raw)
        if isinstance(suggestions, list):
            return [str(s) for s in suggestions[:6]]
    except Exception as exc:
        logger.warning("OpenAI suggestion generation failed: %s", exc)

    return _fallback_suggestions(missing_keywords, ats_score, skill_match_pct)


def _fallback_suggestions(
    missing_keywords: list[str],
    ats_score: float,
    skill_match_pct: float,
) -> list[str]:
    """Rule-based fallback when OpenAI is unavailable."""
    suggestions: list[str] = []

    if missing_keywords:
        top = missing_keywords[:5]
        suggestions.append(
            f"Add these missing keywords to your resume: {', '.join(top)}."
        )

    if skill_match_pct < 50:
        suggestions.append(
            "Your skill overlap with the job description is low. "
            "Tailor your skills section to include more relevant technologies."
        )

    if ats_score < 60:
        suggestions.append(
            "Your ATS score is below average. Consider restructuring your "
            "resume with clear section headers (Experience, Education, Skills)."
        )

    suggestions.append(
        "Quantify your achievements — use numbers, percentages, and dollar "
        "amounts to demonstrate impact (e.g., 'Reduced latency by 40%')."
    )
    suggestions.append(
        "Use a clean, single-column layout with standard fonts to maximize "
        "ATS compatibility."
    )

    return suggestions


# ---------------------------------------------------------------------------
# Core Analysis Logic
# ---------------------------------------------------------------------------


def _analyze(resume_text: str, job_description: str) -> dict[str, Any]:
    """Run the full analysis pipeline and return the result dict."""
    # 1. Sanitize inputs
    resume_clean = _sanitize_text(resume_text)
    jd_clean = _sanitize_text(job_description)

    # 2. Extract skills
    resume_skills = _extract_skills(resume_clean)
    jd_skills = _extract_skills(jd_clean)

    # 3. Keyword match
    keyword_ratio, missing_keywords = _compute_keyword_match(resume_skills, jd_skills)

    # 4. Semantic similarity
    semantic_sim = _compute_semantic_similarity(resume_clean, jd_clean)

    # 5. Experience relevance
    experience_score = _compute_experience_relevance(resume_clean)

    # 6. Formatting
    formatting_score = _compute_formatting_score(resume_clean)

    # 7. Impact metrics
    impact_score = _compute_impact_metrics_score(resume_clean)

    # 8. Readability
    readability_score = _compute_readability_score(resume_clean)

    # 9. Composite ATS score (0-100)
    ats_score = (
        keyword_ratio * 30
        + semantic_sim * 25
        + experience_score * 15
        + formatting_score * 10
        + impact_score * 10
        + readability_score * 10
    )
    ats_score = round(min(max(ats_score, 0.0), 100.0), 2)

    skill_match_pct = round(keyword_ratio * 100, 2)

    # 10. Improvement suggestions
    suggestions = _generate_suggestions(
        resume_clean, jd_clean, missing_keywords, ats_score, skill_match_pct,
    )

    return {
        "ats_score": ats_score,
        "skill_match_percentage": skill_match_pct,
        "missing_keywords": missing_keywords,
        "detected_skills": resume_skills,
        "improvement_suggestions": suggestions,
    }


# ---------------------------------------------------------------------------
# MCP Tool
# ---------------------------------------------------------------------------


@mcp.tool()
def analyze_resume(resume_text: str, job_description: str) -> str:
    """Analyze a resume against a job description and return an ATS compatibility report.

    Args:
        resume_text: The full text content of the candidate's resume.
        job_description: The full text of the target job description.

    Returns:
        A JSON string containing:
        - ats_score (number): Overall ATS compatibility score (0-100).
        - skill_match_percentage (number): Percentage of JD skills found in resume.
        - missing_keywords (string[]): Skills in the JD but not in the resume.
        - detected_skills (string[]): Skills detected in the resume.
        - improvement_suggestions (string[]): Actionable suggestions to improve the resume.
    """
    if not resume_text or not resume_text.strip():
        return json.dumps({"error": "resume_text must not be empty."})
    if not job_description or not job_description.strip():
        return json.dumps({"error": "job_description must not be empty."})

    try:
        result = _analyze(resume_text, job_description)
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.exception("Analysis failed")
        return json.dumps({"error": f"Analysis failed: {str(exc)}"})


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
