from langgraph.graph import StateGraph
from typing import TypedDict
from ai.nodes import *

class ResumeState(TypedDict):
    text: str
    cleaned_text: str
    sections: dict
    confidence: float
    score: float
    suggestions: list
    final_output: dict

builder = StateGraph(ResumeState)

builder.add_node("preprocess", preprocess_node)
builder.add_node("section", section_node)
builder.add_node("llm_section", llm_section_node)
builder.add_node("scoring", scoring_node)
builder.add_node("rag", rag_node)
builder.add_node("merge", merge_node)

builder.set_entry_point("preprocess")

builder.add_edge("preprocess", "section")




def check_confidence(state):
    return "llm_section" if state["confidence"] < 0.6 else "scoring"

builder.add_conditional_edges(
    "section",
    check_confidence,
    {
        "llm_section": "llm_section",
        "scoring": "scoring"
    }
)

builder.add_edge("llm_section", "scoring")
builder.add_edge("scoring", "agent")
builder.add_edge("agent", "merge")

graph = builder.compile()