# ai/agent.py

from ai.rag import rag_search
from ai.llm import call_llm, parse_json


def agent_node(state):
    text = state["cleaned_text"]

    # 🔥 STEP 1: TOOL DECISION
    decision_prompt = f"""
You are an AI system with tools:

1. RAG → general resume improvements
2. BASIC → simple quick evaluation

Decide which to use.

Return ONLY:
- RAG
- BASIC
- BOTH

Resume:
{text}
"""

    decision = call_llm(decision_prompt).strip()

    suggestions = []
    warnings = []

    # 🔥 STEP 2: RAG TOOL
    if "RAG" in decision:
        context = rag_search(text)

        rag_prompt = f"""
You are a resume expert.

Use this knowledge:
{context}

Return JSON:
{{
  "improvements": [],
  "warnings": []
}}

Resume:
{text}
"""
        rag_output = parse_json(call_llm(rag_prompt))

        suggestions.extend(rag_output.get("improvements", []))
        warnings.extend(rag_output.get("warnings", []))

    # 🔥 STEP 3: BASIC TOOL
    if "BASIC" in decision:
        basic_prompt = f"""
Quickly evaluate this resume.

Return JSON:
{{
  "improvements": [],
  "warnings": []
}}

Resume:
{text}
"""
        basic_output = parse_json(call_llm(basic_prompt))

        suggestions.extend(basic_output.get("improvements", []))
        warnings.extend(basic_output.get("warnings", []))

    return {
        **state,
        "suggestions": suggestions,
        "warnings": warnings
    }