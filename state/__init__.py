"""State definitions for AI Interviewer."""

from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages


class InterviewState(TypedDict):
    """State that flows through the interview graph."""
    
    messages: Annotated[list, add_messages]
    candidate_name: str
    job_role: str
    question_count: int  # Track how many questions asked
    current_question_index: int  # Track current question from bank
