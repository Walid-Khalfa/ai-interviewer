"""Tools for AI Interviewer."""

from langchain_core.tools import tool

from config import QUESTION_BANKS, JOB_REQUIREMENTS


@tool
def get_job_requirements(role: str) -> str:
    """Get technical requirements for a role."""
    return JOB_REQUIREMENTS.get(role, "General software engineering skills.")


@tool
def get_interview_question(role: str, question_number: int = 0) -> str:
    """Get a specific interview question for a role. question_number is 0-indexed."""
    questions = QUESTION_BANKS.get(role, QUESTION_BANKS["Backend"])
    if question_number >= len(questions):
        return "END_OF_QUESTIONS"
    return questions[question_number]


@tool
def get_all_questions_for_role(role: str) -> str:
    """Get all available interview questions for a role."""
    questions = QUESTION_BANKS.get(role, [])
    if not questions:
        return "No questions available for this role."
    result = f"Available questions for {role} position:\n\n"
    for i, q in enumerate(questions, 1):
        result += f"{i}. {q}\n"
    return result


@tool
def evaluate_response(response: str) -> str:
    """Analyze the candidate's response for quality."""
    # Handle empty or None input
    if not response:
        return "Assessment: No response provided. Ask the candidate to answer the question."
    
    # Simple analysis - in production, this might call another LLM
    words = response.split()
    word_count = len(words)
    
    # Check for technical keywords that indicate substantive answers
    technical_keywords = [
        "because", "however", "therefore", "example", "experience", 
        "used", "built", "implemented", "designed", "problem", "solution"
    ]
    keyword_count = sum(1 for kw in technical_keywords if kw.lower() in response.lower())
    
    if word_count < 10:
        return "Assessment: Too short. Ask them to elaborate with specific examples."
    elif word_count < 30:
        if keyword_count > 0:
            return f"Assessment: Good length with relevant details ({keyword_count} keywords found)."
        return "Assessment: Adequate length. Follow up with specific examples if needed."
    else:
        if keyword_count >= 2:
            return f"Assessment: Comprehensive response with {keyword_count} relevant keywords. Good depth!"
        return "Assessment: Detailed response. Verify accuracy of technical claims."


# Export all tools
INTERVIEW_TOOLS = [get_job_requirements, get_interview_question, get_all_questions_for_role, evaluate_response]
