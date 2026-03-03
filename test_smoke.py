"""Smoke test for the HireLens MCP analyze_resume tool."""

import json
import os

# Ensure OpenAI key is unset so we exercise the fallback path
os.environ.pop("OPENAI_API_KEY", None)

from server import analyze_resume  # noqa: E402

SAMPLE_RESUME = """
John Doe
Senior Software Engineer

Summary:
Experienced software engineer with 7+ years of experience in building scalable
web applications. Passionate about clean code and agile methodologies.

Experience:

Senior Software Engineer — Acme Corp (2020-Present)
- Led a team of 5 engineers to redesign the payment microservice, reducing
  latency by 40% and saving $200K annually.
- Built REST APIs using Python, Django, and PostgreSQL serving 1M+ requests/day.
- Implemented CI/CD pipelines with GitHub Actions and Docker.
- Improved test coverage from 45% to 92%.

Software Engineer — FooBar Inc (2017-2020)
- Developed real-time dashboards with React, TypeScript, and D3.js.
- Integrated Elasticsearch for full-text search, boosting query speed 3x.
- Mentored 2 junior developers through onboarding and code reviews.

Education:
B.S. Computer Science — State University (2017)

Skills:
Python, JavaScript, TypeScript, React, Django, PostgreSQL, Docker,
GitHub Actions, Elasticsearch, Redis, AWS, Git, Linux, Agile, Scrum

Certifications:
AWS Certified Solutions Architect
"""

SAMPLE_JD = """
We are looking for a Senior Backend Engineer to join our platform team.

Requirements:
- 5+ years of experience in backend development
- Strong proficiency in Python and Go
- Experience with Django or FastAPI
- Solid understanding of PostgreSQL, Redis, and Kafka
- Experience with Docker, Kubernetes, and Terraform
- Familiarity with AWS services (EC2, S3, Lambda, ECS)
- Experience building and maintaining CI/CD pipelines
- Strong communication and teamwork skills
- Knowledge of monitoring tools (Datadog, Prometheus, Grafana)

Nice to have:
- Experience with machine learning pipelines
- Contributions to open source projects
"""

result_json = analyze_resume(SAMPLE_RESUME, SAMPLE_JD)
result = json.loads(result_json)

print("=" * 60)
print("HireLens MCP — Smoke Test Results")
print("=" * 60)
print(f"ATS Score:            {result['ats_score']}")
print(f"Skill Match %:        {result['skill_match_percentage']}")
print(f"Detected Skills:      {result['detected_skills']}")
print(f"Missing Keywords:     {result['missing_keywords']}")
print(f"Suggestions:          {len(result['improvement_suggestions'])} items")
for i, s in enumerate(result["improvement_suggestions"], 1):
    print(f"  {i}. {s}")
print("=" * 60)
print("SMOKE TEST PASSED")
