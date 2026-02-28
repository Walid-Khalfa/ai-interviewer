import uuid
from typing import Annotated, TypedDict, Literal

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# Import question banks from config module
from config import QUESTION_BANKS

# ================= STATE =================
class InterviewState(TypedDict):
    messages: Annotated[list, add_messages]
    candidate_name: str
    job_role: str
    question_count: int  # Track how many questions asked
    current_question_index: int  # Track current question from bank

# ================= TOOLS =================
@tool
def get_job_requirements(role: str) -> str:
    """Get technical requirements for a role."""
    reqs = {
        "Backend": "Python, SQL, API design, scalable systems, Docker, Kubernetes.",
        "Frontend": "React, CSS, Accessibility, State management, TypeScript.",
        "Data Scientist": "Python, Pandas, Scikit-Learn, SQL, Statistics, Machine Learning.",
        "DevOps": "Docker, Kubernetes, CI/CD, AWS/Azure/GCP, Terraform, Prometheus.",
        "Full Stack": "JavaScript/TypeScript, React, Node.js, Python, SQL, Cloud services.",
        "Python Developer": "Python, Django/Flask, SQL, Git, REST APIs, Testing.",
    }
    return reqs.get(role, "General software engineering skills.")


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

tools = [get_job_requirements, get_interview_question, get_all_questions_for_role, evaluate_response]

# ================= MODEL =================
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)
llm_with_tools = llm.bind_tools(tools)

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
        f"Available roles with question banks: Backend, Frontend, Data Scientist, DevOps, Full Stack, Python Developer. "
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
    
    # We prepend the system message to the history for this call only
    messages = [("system", system_msg)] + state["messages"]
    
    response = llm_with_tools.invoke(messages)
    
    # Check if LLM asked a question by looking for question marks in content
    # or if it made a tool call to get_interview_question
    has_question_mark = '?' in response.content if response.content else False
    asked_question = bool(response.content and not response.tool_calls and has_question_mark)
    new_count = count + 1 if asked_question else count
    
    return {"messages": [response], "question_count": new_count}

def tool_node(state: InterviewState):
    """Execute tools."""
    last_msg = state["messages"][-1]
    tool_map = {t.name: t for t in tools}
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
    last_msg = state["messages"][-1]
    if last_msg.tool_calls:
        return "tools"
    return "end"

# ================= GRAPH BUILD =================
builder = StateGraph(InterviewState)

builder.add_node("interviewer", interviewer_node)
builder.add_node("tools", tool_node)

builder.add_edge(START, "interviewer")
builder.add_conditional_edges("interviewer", router, {"tools": "tools", "end": END})
builder.add_edge("tools", "interviewer")

# ADD MEMORY
memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

# ================= MAIN LOOP =================
if __name__ == "__main__":
    print("--- AI INTERVIEWER LIVE ---")
    print("Available roles: " + ", ".join(QUESTION_BANKS.keys()))
    
    # Get and sanitize name input
    name = input("Your Name: ")
    name = name.strip() if name.strip() else "Guest"
    # Basic sanitization - limit length and remove special chars that could affect prompts
    name = name[:50].replace("\n", "").replace("\r", "")
    
    # Get and validate role input
    role = input("Role: ")
    role = role.strip() if role.strip() else "Backend"

    # Validate role
    if role not in QUESTION_BANKS:
        print(f"Warning: Role '{role}' not found in question bank. Using 'Backend'.")
        role = "Backend"

    # Unique thread ID for this conversation
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    # Initialize State
    initial_update = {
        "candidate_name": name,
        "job_role": role,
        "question_count": 0,
        "current_question_index": 0,
        # Injection to start the conversation
        "messages": [("user", "I am ready for my interview.")]
    }

    # First turn (Agent starts)
    for event in graph.stream(initial_update, config=config):
        for val in event.values():
            if "messages" in val:
                msg = val["messages"][-1]
                if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                    print(f"\nAI: {msg.content}")

    # Conversation Loop
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ["quit", "exit"]:
            break

        # Stream the agent's response
        # We only pass the NEW message. MemorySaver loads the rest.
        for event in graph.stream({"messages": [("user", user_input)]}, config=config):
            for val in event.values():
                if "messages" in val:
                    msg = val["messages"][-1]
                    # Only print actual text, not internal tool messages
                    if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                        print(f"\nAI: {msg.content}")
