# HireLens MCP

> Resume Analyzer & ATS Scoring — exposed as a **Model Context Protocol** (MCP) tool server + **REST API with Swagger UI**.

---

## Features

| Capability | Details |
|---|---|
| **ATS Scoring** | Weighted composite score (0-100) across 6 dimensions |
| **Skill Extraction** | Pattern-matching against 200+ technology & soft-skill terms |
| **Semantic Similarity** | `sentence-transformers` cosine similarity between resume ↔ JD |
| **Missing Keywords** | Identifies JD skills absent from the resume |
| **Improvement Suggestions** | Generated via OpenAI (`gpt-4o-mini`) with rule-based fallback |
| **Prompt Injection Guard** | Regex-based sanitization of adversarial inputs |

### Score Formula

| Weight | Dimension |
|--------|-----------|
| 30% | Keyword match |
| 25% | Semantic similarity |
| 15% | Experience relevance (heuristic) |
| 10% | Formatting quality |
| 10% | Impact metrics detection |
| 10% | Readability |

---

## Prerequisites

- **Python 3.11+**
- An **OpenAI API key** (for suggestion generation; the tool still works without one using rule-based fallback)

---

## Installation

```bash
# Clone / navigate to the project
cd HireLens_MCP

# Create a virtual environment
python -m venv .venv

# Activate it
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Configure Environment

```bash
# Copy the example env file
cp .env.example .env

# Edit .env and add your OpenAI key
OPENAI_API_KEY=sk-...
```

---

## Running the Server

### MCP Server (stdio transport — for Claude Desktop / Cursor)

```bash
python server.py
```

The server communicates over **stdin/stdout** using the MCP JSON-RPC protocol.

### With the MCP CLI inspector (for testing)

```bash
mcp dev server.py
```

### REST API with Swagger UI

```bash
python api.py
```

Then open **http://localhost:8000/docs** for the interactive **Swagger UI**, or **http://localhost:8000/redoc** for ReDoc.

#### REST Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/api/v1/analyze` | Analyze resume against a job description |
| `POST` | `/api/v1/extract-skills` | Extract skills from any text |
| `GET` | `/api/v1/skills` | List all recognized skill categories |

---

## Claude Desktop Configuration

Add the following to your Claude Desktop config file:

- **macOS**: `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows**: `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "hirelens": {
      "command": "python",
      "args": ["C:\\Manojkumar\\development\\HireLens_MCP\\server.py"],
      "env": {
        "OPENAI_API_KEY": "sk-your-key-here"
      }
    }
  }
}
```

> **Tip:** Replace the `args` path with the absolute path to `server.py` on your system. On macOS/Linux use forward slashes.

---

## Cursor MCP Configuration

Add to `.cursor/mcp.json` in your project root (or global settings):

```json
{
  "mcpServers": {
    "hirelens": {
      "command": "python",
      "args": ["C:\\Manojkumar\\development\\HireLens_MCP\\server.py"],
      "env": {
        "OPENAI_API_KEY": "sk-your-key-here"
      }
    }
  }
}
```

---

## Tool Reference

### `analyze_resume`

**Input Schema:**

```json
{
  "resume_text": "string — full text of the resume",
  "job_description": "string — full text of the target job posting"
}
```

**Output Schema:**

```json
{
  "ats_score": 72.5,
  "skill_match_percentage": 65.0,
  "missing_keywords": ["kubernetes", "terraform", "kafka"],
  "detected_skills": ["python", "django", "react", "aws", "docker", "git"],
  "improvement_suggestions": [
    "Add these missing keywords to your resume: kubernetes, terraform, kafka.",
    "Quantify your achievements with numbers and percentages.",
    "Include a dedicated Skills section with relevant technologies."
  ]
}
```

---

## Project Structure

```
HireLens_MCP/
├── server.py            # MCP server — core analysis engine
├── api.py               # FastAPI REST wrapper with Swagger UI
├── test_smoke.py        # Smoke test script
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
└── README.md            # This file
```

---

## License

MIT
