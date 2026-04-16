from services.pdfparser import clean_text, normalize_text, detect_sections
from services.section_detection_llm import detect_sections_rule
from ai.rag import rag_search
from ai.llm import call_llm, parse_json
from models.AutoModel import tokenizer, model,predict_score


def preprocess_node(state):
    text = state["text"]
    text = clean_text(text)
    text = normalize_text(text)
    return {**state, "cleaned_text": text}


def section_node(state):
    sections, confidence = detect_sections_rule(state["cleaned_text"])
    return {**state, "sections": sections, "confidence": confidence}


def llm_section_node(state):
    text = state["cleaned_text"]

    prompt = f"""
Extract resume sections in JSON:
{{
 "education": "", "experience": "", "skills": "", "projects": "", "other": ""
}}
{text}
"""

    raw = call_llm(prompt)
    sections = parse_json(raw)

    return {**state, "sections": sections, "confidence": 0.9}


def scoring_node(state):
    text = state["cleaned_text"]

    score = predict_score(text)

    # rule boost
    if "project" in text.lower():
        score += 5

    if "python" in text.lower():
        score += 5

    score = min(score, 100)

    return {**state, "score": score}


def rag_node(state):
    text = state["cleaned_text"]

    context = rag_search(text)

    prompt = f"""
Use this knowledge:
{context}

Give improvements in JSON:
{{ "improvements": [], "warnings": [] }}

{text}
"""

    raw = call_llm(prompt)
    result = parse_json(raw)

    return {**state, "suggestions": result.get("improvements", [])}


def merge_node(state):
    return {
        **state,
        "final_output": {
            "score": state["score"],
            "suggestions": state["suggestions"],
            "sections": state["sections"]
        }
    }