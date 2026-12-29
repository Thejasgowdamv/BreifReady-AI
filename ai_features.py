import os
from groq import Groq

# Groq client setup (reads GROQ_API_KEY from environment)
def get_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found. Set it in Render Environment Variables or your local .env file.")
    return Groq(api_key=api_key)

MODEL_NAME = "openai/gpt-oss-120b"

def _call_groq(system_prompt: str, user_prompt: str) -> str:
    client = get_client()
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
    )
    return response.choices[0].message.content


# 1. AI Client Question Generator
def generate_client_questions(client_statement: str) -> str:
    system_prompt = (
        "You are a senior product manager and business analyst. "
        "Your job is to spot unclear or incomplete details in a client's project request "
        "and generate concise, high-impact follow-up questions to clarify the scope."
    )
    user_prompt = f"""
Read the following client request and generate 5 to 7 focused follow-up questions.
Group them briefly if helpful (e.g., Scope, Users, Constraints, Timeline).

Client Request:
{client_statement}
"""
    return _call_groq(system_prompt, user_prompt)


# 2. Smart Requirement Analyzer
def analyze_requirements(client_statement: str, client_updates: str = "") -> str:
    system_prompt = (
        "You are a sharp software architect and requirement analyst. "
        "Analyze project requests for gaps, ambiguities, and contradictions, "
        "and provide practical suggestions to fix each issue."
    )
    updates_block = f"\n\nAdditional Client Updates:\n{client_updates}" if client_updates.strip() else ""
    user_prompt = f"""
Analyze the following project requirement and return your response with these exact 3 sections:

### 1. Missing Requirements
- List key details that are missing before development can start.

### 2. Ambiguous Statements
- Quote or point out vague parts and explain what needs clarification.

### 3. Conflicting Requirements & Suggestions
- Highlight any contradictions (if none, mention potential risks) and give concrete suggestions.

Client Request:
{client_statement}{updates_block}
"""
    return _call_groq(system_prompt, user_prompt)


# 3. AI Project Blueprint Generator
def generate_project_blueprint(client_statement: str, analysis_output: str = "") -> str:
    system_prompt = (
        "You are a technical lead preparing a clean, development-ready project blueprint "
        "for a client and engineering team."
    )
    analysis_block = f"\n\nRequirement Analysis:\n{analysis_output}" if analysis_output.strip() else ""
    user_prompt = f"""
Create a structured, professional Project Blueprint in Markdown based on the details below.
Include these exact sections:

### 1. Project Summary & Core Brief
### 2. Proposed Modules & Features
### 3. Recommended Tech Stack
### 4. Development Roadmap & Estimated Timeline
### 5. Key Risks & Next Steps

Client Request:
{client_statement}{analysis_block}
"""
    return _call_groq(system_prompt, user_prompt)