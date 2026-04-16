from pypdf import PdfReader
import re
from services.section_detection_llm import detect_sections_llm, detect_sections_rule

def extract_text(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()

    
    return text

def clean_text(text: str) -> str:
    # Remove extra spaces and line breaks
    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r'\s+', ' ', text)

    # Remove page numbers (common patterns)
    text = re.sub(r'Page \d+ of \d+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\b\d+\b', lambda m: m.group() if len(m.group()) > 2 else '', text)

    # Remove special characters (keep basic punctuation)
    text = re.sub(r'[^\w\s.,:;@\-()%/]', '', text)

    # Normalize common abbreviations
    text = normalize_text(text)
    print("Cleaned Text:", text)  # Debug: print the first 500 characters of cleaned text

    return text.strip()


def normalize_text(text: str) -> str:
    replacements = {
        r'\byrs\b': 'years',
        r'\byrs.\b': 'years',
        r'\bexp\b': 'experience',
        r'\bproj\b': 'project',
        r'\bdept\b': 'department',
    }

    for pattern, replacement in replacements.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    print("Normalized Text:", text)  # Debug: print the first 500 characters of normalized text
    return text

def detect_sections(text: str):
    cleaned = clean_text(text)

    # rule_sections, confidence = detect_sections_rule(cleaned)
    # print(rule_sections)
    # print("Rule-based confidence:", confidence)  # Debug: print confidence score

    # threshold tuning
    # if confidence < 0.5:
    llm_sections = detect_sections_llm(cleaned)
    print(llm_sections)  # Debug: print LLM-detected sections
    print("LLM-based confidence:", confidence)  # Debug: print LLM confidence score

    return llm_sections

