"""Graph nodes and builder for AI Interviewer."""

from typing import Annotated, TypedDict, Literal

from langchain_core.messages import AIMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from config import QUESTION_BANKS, MODEL_CONFIG
from state import InterviewState
from tools import INTERVIEW_TOOLS


# ================= LLM SETUP =================
def create_llm():
    """Create and return configured LLM instance."""
    return ChatGoogleGenerativeAI(
        model=MODEL_CONFIG["model"],
        temperature=MODEL_CONFIG["temperature"]
    )


# ================= NODES =================
def interviewer_node(state: InterviewState):
    """Main logic: Interview the candidate using role-specific questions."""
    name = state["candidate_name"]
    role = state["job_role"]
    count = state.get("question_count", 0)
    question_index = state.get("current_question_index", 0)
    
    # Get available questions for this role
    role_questions = QUESTION_BANKS.get(role, QUESTION_BANKS["Backend"])
    questions_remaining = len(role_questions) - question_index
    
    # System prompt injection
    system_msg = (
        f"You are an expert technical interviewer for a {role} position. "
        f"Candidate name: {name}. "
        f"You have asked {count} questions so far. "
        f"There are {questions_remaining} questions remaining in your question bank. "
        f"Current question index: {question_index}. "
        f"Available roles with question banks: {', '.join(QUESTION_BANKS.keys())}. "
        "\n\nCRITICAL INSTRUCTIONS:\n"
        "1. You MUST use the get_interview_question tool to get the next question. "
        f"   - Call it with: role='{role}', question_number={question_index}\n"
        "2. DO NOT ask your own questions - only use questions from the question bank.\n"
        "3. After getting the question from the tool, present it to the candidate.\n"
        "4. Wait for their answer before asking the next question.\n"
        "5. After the candidate answers, evaluate their response using the evaluate_response tool.\n"
        "6. Then call get_interview_question again with the next question_number to continue.\n"
        "7. If the tool returns 'END_OF_QUESTIONS', thank the candidate and provide a summary.\n"
        "\n"
        "Be professional but encouraging. Keep questions concise."
    )
    
    # Create LLM with tools
    llm = create_llm()
    llm_with_tools = llm.bind_tools(INTERVIEW_TOOLS)
    
    # We prepend the system message to the history for this call only
    messages = [("system", system_msg)] + state["messages"]
    
    response = llm_with_tools.invoke(messages)
    
    # Check if LLM asked a question (contains "?" and no tool calls)
    has_question_mark = '?' in response.content if response.content else False
    asked_question = bool(response.content and not response.tool_calls and has_question_mark)
    new_count = count + 1 if asked_question else count
    
    return {"messages": [response], "question_count": new_count}


def tool_node(state: InterviewState):
    """Execute tools."""
    last_msg = state["messages"][-1]
    tool_map = {t.name: t for t in INTERVIEW_TOOLS}
    results = []
    current_index = state.get("current_question_index", 0)
    role = state["job_role"]
    role_questions = QUESTION_BANKS.get(role, QUESTION_BANKS["Backend"])
    question_index_incremented = False  # Track if increment happened this turn
    
    for call in last_msg.tool_calls:
        tool_func = tool_map[call["name"]]
        res = tool_func.invoke(call["args"])
        results.append(ToolMessage(content=str(res), tool_call_id=call["id"]))
        
        # Track question index if get_interview_question was called
        # Only increment ONCE per turn, regardless of how many tool calls
        if call["name"] == "get_interview_question" and not question_index_incremented:
            # Get the question that was returned (from the tool result)
            tool_result_content = str(res)
            # Only increment if we got a valid question (not END_OF_QUESTIONS)
            if tool_result_content != "END_OF_QUESTIONS" and current_index < len(role_questions):
                current_index = current_index + 1
                question_index_incremented = True
    
    return {"messages": results, "current_question_index": current_index}


# ================= ROUTING =================
def router(state: InterviewState) -> Literal["tools", "end"]:
    """Route to tools if LLM made tool calls, otherwise end."""
    last_msg = state["messages"][-1]
    if last_msg.tool_calls:
        return "tools"
    return "end"


# ================= GRAPH BUILDER =================
def create_interview_graph() -> StateGraph:
    """Build and compile the interview graph."""
    builder = StateGraph(InterviewState)
    
    builder.add_node("interviewer", interviewer_node)
    builder.add_node("tools", tool_node)
    
    builder.add_edge(START, "interviewer")
    builder.add_conditional_edges("interviewer", router, {"tools": "tools", "end": END})
    builder.add_edge("tools", "interviewer")
    
    # Add memory for conversation persistence
    memory = MemorySaver()
    graph = builder.compile(checkpointer=memory)
    
    return graph
