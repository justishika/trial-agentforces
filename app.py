import os
import json
import argparse
import google.generativeai as genai
from typing import Any

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
genai.configure(api_key=GEMINI_API_KEY)
MODEL_NAME = "gemini-pro" # or "gemini-pro-vision" for multimodal
def gemini_chat(messages: list[str], temperature: float = 0.2, max_tokens: int = 2048) -> str:
    model = genai.GenerativeModel(MODEL_NAME)
    response = model.generate_content(messages, generation_config={"temperature": temperature, "max_output_tokens": max_tokens})
    return response.text

# --- Tools ---
class FileReaderTool:
    name: str = "file_reader"
    description: str = "Reads a legal document from a file path."
    def _run(self, file_path):
        if file_path.lower().endswith('.pdf'):
            try:
                from PyPDF2 import PdfReader
            except ImportError:
                raise ImportError("PyPDF2 is required for PDF support. Please install it with 'pip install PyPDF2'.")
            reader = PdfReader(file_path)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            return text
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        except UnicodeDecodeError:
            with open(file_path, "r", encoding="ISO-8859-1") as f:
                return f.read()

class SummarizeTool:
    name: str = "summarize"
    description: str = "Summarizes a section of legal text."
    def _run(self, text):
        prompt = f"You are a legal AI assistant. Summarize the following legal section in 2-3 bullet points:\n{text}"
        return gemini_chat([prompt])

class ClauseMatchTool:
    name: str = "clause_match"
    description: str = "Checks if a clause from the checklist is present in the document section."
    def _run(self, section, clause):
        prompt = f"You are a legal AI assistant. Does the following section address this checklist item?\nSection: {section}\nChecklist: {clause}\nAnswer yes/no and explain."
        return gemini_chat([prompt])

class JSONReportTool:
    name: str = "json_report"
    description: str = "Writes a structured JSON report to a file."
    def _run(self, report, out_path):
        if out_path:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            return f"Report saved to {out_path}"
        return report

# --- Agent Reasoning Steps ---
def agent_reasoning(file_path, checklist_path, out_path):
    # Read files
    doc_text = FileReaderTool()._run(file_path)
    checklist = json.loads(FileReaderTool()._run(checklist_path))

    # Split document into sections (simple split by paragraphs)
    sections = [s.strip() for s in doc_text.split('\n\n') if s.strip()]
    if not sections:
        sections = [doc_text]

    # Summarize the entire document in 2-3 main bullet points
    summary_prompt = f"You are a legal AI assistant. Summarize the following legal document in 2-3 concise bullet points, focusing only on the main business terms and avoiding repetition or subheadings:\n{doc_text}"
    try:
        summary = gemini_chat([summary_prompt])
    except Exception as e:
        return {
            "error": f"Gemini API error: {str(e)}"
        }

    # Checklist validation
    validation = {}
    for clause_name, clause_text in checklist.items():
        found = False
        for sec in sections:
            match_result = ClauseMatchTool()._run(sec, clause_text)
            if "yes" in match_result.lower():
                validation[clause_name] = {
                    "status": "COMPLIANT",
                    "reason": match_result,
                    "suggested_fix": "",
                    "severity": "low"
                }
                found = True
                break
        if not found:
            validation[clause_name] = {
                "status": "MISSING",
                "reason": "Clause not found in document.",
                "suggested_fix": f"Add clause: {clause_text}",
                "severity": "high"
            }

    # Red flags and follow-up questions
    prompt_redflags = (
        "You are a legal AI assistant. Read the following legal document and checklist validation. "
        "List any risky terms, missing clauses, or red flags. "
        "Suggest 3 follow-up questions for a lawyer."
        f"\nDocument Summary:\n{summary}\nValidation:\n{json.dumps(validation, indent=2)}"
    )
    try:
        redflag_response = gemini_chat([prompt_redflags])
    except Exception as e:
        redflag_response = f"Gemini API error: {str(e)}"
    red_flags = []
    questions = []
    for line in redflag_response.split('\n'):
        if "red flag" in line.lower() or "risk" in line.lower():
            red_flags.append(line)
        if "?" in line:
            questions.append(line)

    # Build report
    report = {
        "summary": summary,
        "validation": validation,
        "red_flags": red_flags,
        "questions": questions
    }
    JSONReportTool()._run(report, out_path)
    return report
    # ...existing code...