"""Main entry point for AI Interviewer application."""

import os
import uuid
import sys
from pathlib import Path

# Try to load from .env file if python-dotenv is available
try:
    from dotenv import load_dotenv
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    # python-dotenv not installed, try manual .env loading
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key, value)

from langchain_core.messages import AIMessage

from config import QUESTION_BANKS, APP_CONFIG
from graph import create_interview_graph


# ================= UI UTILITIES =================
class Colors:
    """ANSI color codes for terminal output."""
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BOLD = '\033[1m'
    CYAN = '\033[96m'
    MAGENTA = '\033[95m'
    END = '\033[0m'
    DIM = '\033[2m'


def print_header():
    """Print application header."""
    print(f"\n{Colors.CYAN}{Colors.BOLD}" + "=" * 50)
    print("       AI INTERVIEWER - Technical Interview")
    print("=" * 50 + f"{Colors.END}\n")


def print_role_menu():
    """Print available roles in a formatted menu."""
    print(f"{Colors.YELLOW}Available roles:{Colors.END}")
    for i, role in enumerate(QUESTION_BANKS.keys(), 1):
        print(f"  {Colors.GREEN}{i}.{Colors.END} {role}")
    print()


def print_message(sender: str, text: str, is_ai: bool = True):
    """Print a formatted message."""
    if is_ai:
        print(f"\n{Colors.BLUE}{Colors.BOLD}AI:{Colors.END} {text}")
    else:
        print(f"\n{Colors.GREEN}{Colors.BOLD}You:{Colors.END} {text}")


def print_system(message: str):
    """Print a system message."""
    print(f"{Colors.DIM}{message}{Colors.END}")


def print_error(message: str):
    """Print an error message."""
    print(f"{Colors.RED}{Colors.BOLD}Error:{Colors.END} {message}")


def print_success(message: str):
    """Print a success message."""
    print(f"{Colors.GREEN}{message}{Colors.END}")


def print_divider():
    """Print a visual divider."""
    print(f"{Colors.DIM}" + "-" * 50 + f"{Colors.END}")


def get_user_input(prompt: str, default: str = "") -> str:
    """Get user input with custom prompt styling."""
    if default:
        user_input = input(f"{Colors.CYAN}{prompt}{Colors.END} [{default}]: ")
        return user_input if user_input.strip() else default
    return input(f"{Colors.CYAN}{prompt}{Colors.END}: ")


def sanitize_input(user_input: str, max_length: int = 50) -> str:
    """Sanitize user input by trimming and removing special characters."""
    if not user_input:
        return ""
    sanitized = user_input.strip()[:max_length]
    # Remove newlines and carriage returns that could affect prompts
    return sanitized.replace("\n", "").replace("\r", "")


def print_help():
    """Print help information."""
    print(f"""
{Colors.BOLD}Commands:{Colors.END}
  {Colors.GREEN}quit{Colors.END} or {Colors.GREEN}exit{Colors.END}  - End the interview
  {Colors.GREEN}help{Colors.END}         - Show this help message
  {Colors.GREEN}roles{Colors.END}       - Show available roles
  {Colors.GREEN}clear{Colors.END}       - Clear the screen
""")


def main():
    """Run the AI Interviewer application."""
    print_header()
    print_system("Welcome! Let's get you set up for a technical interview.\n")
    
    # Get and sanitize name input
    name = get_user_input("Your Name", APP_CONFIG["default_name"])
    name = sanitize_input(name, APP_CONFIG["max_name_length"])
    name = name if name else APP_CONFIG["default_name"]
    print_system(f"Nice to meet you, {name}!\n")
    
    # Show role menu and get role input
    print_role_menu()
    role = get_user_input("Select Role", APP_CONFIG["default_role"])
    role = sanitize_input(role)
    
    # Validate role
    if role not in QUESTION_BANKS:
        print_error(f"Role '{role}' not found in question bank.")
        print_system(f"Using default role: {APP_CONFIG['default_role']}\n")
        role = APP_CONFIG["default_role"]
    
    print_success(f"Role selected: {role}")
    print_divider()
    print_system("Starting interview...\n")
    
    # Create the interview graph
    graph = create_interview_graph()
    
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
    print_system("AI is preparing your first question...")
    for event in graph.stream(initial_update, config=config):
        for val in event.values():
            if "messages" in val:
                msg = val["messages"][-1]
                if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                    print_divider()
                    print_message("AI", msg.content)
    
    print_divider()
    print_system("Interview in progress. Type 'help' for commands.\n")
    
    # Conversation Loop
    while True:
        user_input = input(f"{Colors.CYAN}You:{Colors.END} ")
        command = user_input.lower().strip()
        
        if command in ["quit", "exit", "q"]:
            print_divider()
            print_success("Thank you for using AI Interviewer!")
            print_system("Hope your interview went well!")
            print_divider()
            break
        
        if command in ["help", "h", "?"]:
            print_help()
            continue
        
        if command in ["roles"]:
            print_role_menu()
            continue
        
        if command in ["clear", "cls"]:
            os.system("cls" if os.name == "nt" else "clear")
            print_header()
            continue
        
        # Stream the agent's response
        user_input = sanitize_input(user_input)
        if not user_input:
            print_system("Please enter a response.")
            continue
        for event in graph.stream({"messages": [("user", user_input)]}, config=config):
            for val in event.values():
                if "messages" in val:
                    msg = val["messages"][-1]
                    # Only print actual text, not internal tool messages
                    if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                        print_divider()
                        print_message("AI", msg.content)


if __name__ == "__main__":
    # Verify API key is set
    if not os.environ.get("GOOGLE_API_KEY"):
        print(f"{Colors.RED}{Colors.BOLD}Error: GOOGLE_API_KEY environment variable is not set!{Colors.END}")
        print(f"\n{Colors.YELLOW}Please set it with:{Colors.END}")
        print(f"  {Colors.CYAN}Windows:{Colors.END} set GOOGLE_API_KEY=your_api_key")
        print(f"  {Colors.CYAN}Mac/Linux:{Colors.END} export GOOGLE_API_KEY=your_api_key")
        print()
        sys.exit(1)
    
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n\n{Colors.YELLOW}Interview interrupted. Goodbye!{Colors.END}")
    except Exception as e:
        print(f"\n{Colors.RED}{Colors.BOLD}An error occurred:{Colors.END} {str(e)}")
        print_system("Please try again or restart the application.")
        sys.exit(1)
