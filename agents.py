import os
import io
import requests
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

# Max characters to send to the LLM (~1.5K tokens, safe for Groq free tier)
MAX_TEXT_CHARS = 6000

# Initialize EasyOCR reader once (lazy loaded on first use)
_ocr_reader = None

def get_ocr_reader():
    """Lazy-load EasyOCR reader to avoid slow startup."""
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        _ocr_reader = easyocr.Reader(['en'], gpu=False)
    return _ocr_reader

def call_groq(sys_msg, user_msg):
    # Truncate overly long text to prevent 413 errors
    if len(user_msg) > MAX_TEXT_CHARS:
        user_msg = user_msg[:MAX_TEXT_CHARS] + "\n\n[... TEXT TRUNCATED DUE TO LENGTH ...]"
    
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg}
        ],
        "temperature": 0.7,
        "max_tokens": 2048
    }
    try:
        response = requests.post(f"{GROQ_BASE_URL}/chat/completions", headers=headers, json=payload)
        response.raise_for_status()
        return response.json()['choices'][0]['message']['content']
    except Exception as e:
        return f"Error: {str(e)}"

def ocr_image(image_bytes):
    """
    Uses EasyOCR (local library) to extract text from images.
    No API calls needed — runs entirely on your machine.
    Handles printed text, scanned documents, and handwritten notes.
    """
    reader = get_ocr_reader()
    results = reader.readtext(image_bytes, detail=0, paragraph=True)
    return "\n".join(results)

def format_sys_msg(base_sys, user_instruction):
    if user_instruction:
        return f"{base_sys} Additional user instructions: {user_instruction}"
    return base_sys

# Agent 1
def DataExtractionAgent(test_report_text, user_instruction=None):
    sys = format_sys_msg(
        "You are an academic document analyst. If the source material is messy, unordered, or mixed across multiple supporting documents, "
        "reorganize it into a clean, feasible study brief. Extract scores or performance data when present, identify strong and weak topics, "
        "summarize key concepts, and clearly separate facts from missing information. Keep the response concise but well structured.",
        user_instruction
    )
    return call_groq(sys, test_report_text)

# Agent 2
def QuizGenerationAgent(weak_topics, user_instruction=None):
    sys = format_sys_msg(
        "You are a quiz generator. Generate questions based on the provided content, including any supporting documents in the prompt context. "
        "Format each question clearly with numbering. For MCQs, provide 4 options (A-D) and the correct answer. "
        "For short questions, provide a 2-3 line answer. For long questions, provide detailed answers.",
        user_instruction
    )
    return call_groq(sys, weak_topics)

# Agent 3
def StudyPlanAgent(performance_data, user_instruction=None):
    sys = format_sys_msg(
        "Create a practical study plan based on the provided material and any supporting documents. "
        "When the input is messy, first infer the student's situation, then build a feasible plan with priorities, weak areas, and next steps.",
        user_instruction
    )
    return call_groq(sys, performance_data)

# Agent 4
def QueryAssistantAgent(student_query, user_instruction=None):
    sys = format_sys_msg(
        "You are a helpful tutor. Answer the user's actual question directly and clearly. "
        "Do not turn the reply into a generic summary or a list of unrelated questions.",
        user_instruction
    )
    return call_groq(sys, student_query)
