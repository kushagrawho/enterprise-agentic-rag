import logfire
from app.agents.state import AgentState
from app.gateway import get_langchain_llm

_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = get_langchain_llm(feature="planner")
    return _llm


def planner_node(state: AgentState):
    """
    The Planner determines if a search is needed based on the ENTIRE conversation.
    """
    history = ""
    for msg in state.get("messages", [])[:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"

    user_message = (
        state["messages"][-1]["content"]
        if state.get("messages")
        else state.get("current_query", "")
    )

    prompt = f"""
    You are an intelligent Assistant Planner.
    Analyze the conversation history and the latest user message.

    CONVERSATION HISTORY:
    {history}

    LATEST MESSAGE:
    "{user_message}"

    Task:
    1. If the latest message is a greeting (hi, hello) or a question that can be answered using ONLY the conversation history above (e.g., "what is my name"), respond with 'CONVERSATIONAL'.
    2. If it is a technical question about Kubernetes, Intel, Databricks, or Networking that requires fresh documentation, output a refined search query.

    Output ONLY 'CONVERSATIONAL' or the search query.
    """

    with logfire.span("🧠 Planner Decision"):
        decision = _get_llm().invoke(prompt).content.strip()
        logfire.info(f"Intent identified: {decision}")

    if decision.upper() == "CONVERSATIONAL":
        return {
            "original_query": user_message,
            "current_query": "CONVERSATIONAL",
            "retrieval_grade": "skipped",
            "retry_count": 0,
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"],
        }

    return {
        "original_query": user_message,
        "current_query": decision,
        "retrieval_grade": "pending",
        "retry_count": 0,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"],
    }
