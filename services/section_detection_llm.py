import requests
import json

SECTION_KEYWORDS = {
    "education": ["education", "academic", "qualification"],
    "experience": ["experience", "work history", "employment", "professional"],
    "skills": ["skills", "technical skills", "technologies", "stack"],
    "projects": ["projects", "portfolio"],
}

def detect_sections_rule(text: str):
    lines = text.split("\n")

    sections = {}
    current_section = "other"
    sections[current_section] = []

    hits = 0

    for line in lines:
        clean = line.strip().lower()

        # heading detection (IMPORTANT)
        if len(clean) < 50:
            for sec, keywords in SECTION_KEYWORDS.items():
                if any(k in clean for k in keywords):
                    current_section = sec
                    sections.setdefault(current_section, [])
                    hits += 1
                    break

        sections[current_section].append(line.strip())

    # confidence score
    confidence = hits / max(len(SECTION_KEYWORDS), 1)

    return {k: " ".join(v) for k, v in sections.items()}, confidence




def detect_sections_llm(text: str):
    prompt = f"""
You are a strict resume parser.

Extract sections and return ONLY valid JSON.

Schema:
{{
  "education": "",
  "experience": "",
  "skills": "",
  "projects": "",
  "other": ""
}}

Rules:
- Do not explain
- Do not add extra keys
- Fill missing with ""

Text:
{text}
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3",
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0}
        }
    )

    raw = response.json()["response"]
    print(raw)

    # 🔒 strict JSON extraction
    try:
        json_start = raw.find("{")
        json_end = raw.rfind("}") + 1
        parsed = json.loads(raw[json_start:json_end])
    except:
        parsed = {"education": "", "experience": "", "skills": "", "projects": "", "other": text}

    return parsed