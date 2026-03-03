"""
HireLens REST API
=================
FastAPI wrapper around the HireLens analysis engine.
Provides Swagger UI at /docs and ReDoc at /redoc.

Run:
    uvicorn api:app --reload --port 8000
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Re-use the analysis engine from the MCP server module
from server import _analyze, _extract_skills, _sanitize_text, ALL_SKILLS, SKILL_CATEGORIES

# ---------------------------------------------------------------------------
# Pydantic Models (request / response)
# ---------------------------------------------------------------------------


class ResumeAnalysisRequest(BaseModel):
    """Input payload for resume analysis."""

    resume_text: str = Field(
        ...,
        min_length=1,
        description="The full text content of the candidate's resume.",
        json_schema_extra={
            "example": (
                "John Doe\nSenior Software Engineer\n\n"
                "Experience:\n- 5 years Python, Django, AWS\n"
                "- Led team of 4 engineers\n- Reduced deploy time by 60%\n\n"
                "Skills: Python, Django, React, Docker, AWS, Git\n\n"
                "Education:\nB.S. Computer Science"
            )
        },
    )
    job_description: str = Field(
        ...,
        min_length=1,
        description="The full text of the target job description.",
        json_schema_extra={
            "example": (
                "Senior Backend Engineer\n\nRequirements:\n"
                "- 5+ years Python\n- Django or FastAPI\n"
                "- AWS, Docker, Kubernetes\n- PostgreSQL, Redis, Kafka\n"
                "- Strong communication skills"
            )
        },
    )


class ResumeAnalysisResponse(BaseModel):
    """Structured ATS analysis result."""

    ats_score: float = Field(
        ...,
        ge=0,
        le=100,
        description="Overall ATS compatibility score (0-100).",
        json_schema_extra={"example": 72.5},
    )
    skill_match_percentage: float = Field(
        ...,
        ge=0,
        le=100,
        description="Percentage of JD-required skills found in the resume.",
        json_schema_extra={"example": 65.0},
    )
    missing_keywords: list[str] = Field(
        ...,
        description="Skills present in the JD but absent from the resume.",
        json_schema_extra={"example": ["kubernetes", "terraform", "kafka"]},
    )
    detected_skills: list[str] = Field(
        ...,
        description="Skills detected in the resume.",
        json_schema_extra={"example": ["python", "django", "react", "aws", "docker", "git"]},
    )
    improvement_suggestions: list[str] = Field(
        ...,
        description="Actionable suggestions to improve the resume.",
        json_schema_extra={
            "example": [
                "Add these missing keywords: kubernetes, terraform, kafka.",
                "Quantify achievements with numbers and percentages.",
            ]
        },
    )


class ErrorResponse(BaseModel):
    """Error payload."""

    detail: str


class HealthResponse(BaseModel):
    """Health check payload."""

    status: str = "ok"
    service: str = "HireLens API"
    version: str = "1.0.0"


class SkillCategoriesResponse(BaseModel):
    """Available skill categories and their terms."""

    total_skills: int
    categories: dict[str, list[str]]


class ExtractSkillsRequest(BaseModel):
    """Input for standalone skill extraction."""

    text: str = Field(
        ...,
        min_length=1,
        description="Any text to extract skills from.",
        json_schema_extra={"example": "Proficient in Python, React, and AWS with Docker experience."},
    )


class ExtractSkillsResponse(BaseModel):
    """Extracted skills result."""

    detected_skills: list[str]
    count: int


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

DESCRIPTION = """\
## HireLens API 🔍

Analyze resumes against job descriptions and get an **ATS compatibility score**
with actionable improvement suggestions.

### Score Breakdown

| Weight | Dimension |
|--------|-----------|
| 30 % | Keyword match |
| 25 % | Semantic similarity |
| 15 % | Experience relevance |
| 10 % | Formatting quality |
| 10 % | Impact metrics |
| 10 % | Readability |

### Features
- 🎯 **200+ skill taxonomy** across 8 categories
- 🧠 **Semantic similarity** via sentence-transformers
- 💡 **AI-powered suggestions** via OpenAI (with fallback)
- 🛡️ **Prompt injection protection**
"""

app = FastAPI(
    title="HireLens API",
    description=DESCRIPTION,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    contact={
        "name": "HireLens",
    },
    license_info={
        "name": "MIT",
    },
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health check",
)
async def health_check():
    """Returns service health status."""
    return HealthResponse()


@app.post(
    "/api/v1/analyze",
    response_model=ResumeAnalysisResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input"},
        500: {"model": ErrorResponse, "description": "Analysis engine error"},
    },
    tags=["Resume Analysis"],
    summary="Analyze a resume against a job description",
    description=(
        "Parses the resume, extracts skills, computes semantic similarity "
        "against the job description, and returns a weighted ATS score "
        "along with missing keywords and improvement suggestions."
    ),
)
async def analyze_resume_endpoint(payload: ResumeAnalysisRequest):
    """
    **Analyze a resume** against a given job description.

    The response includes:
    - An overall **ATS score** (0-100)
    - The **skill match percentage**
    - A list of **missing keywords**
    - **Detected skills** from the resume
    - **Improvement suggestions** (AI-generated or rule-based)
    """
    try:
        result = _analyze(payload.resume_text, payload.job_description)
        return ResumeAnalysisResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(exc)}")


@app.post(
    "/api/v1/extract-skills",
    response_model=ExtractSkillsResponse,
    tags=["Utilities"],
    summary="Extract skills from arbitrary text",
    description="Scans the provided text against the 200+ skill taxonomy and returns all matches.",
)
async def extract_skills_endpoint(payload: ExtractSkillsRequest):
    """Extract recognized skills from any text snippet."""
    cleaned = _sanitize_text(payload.text)
    skills = _extract_skills(cleaned)
    return ExtractSkillsResponse(detected_skills=skills, count=len(skills))


@app.get(
    "/api/v1/skills",
    response_model=SkillCategoriesResponse,
    tags=["Utilities"],
    summary="List all recognized skill categories",
    description="Returns every skill in the taxonomy, grouped by category.",
)
async def list_skills():
    """Return the full skill taxonomy used by the analyzer."""
    return SkillCategoriesResponse(
        total_skills=len(ALL_SKILLS),
        categories=SKILL_CATEGORIES,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
