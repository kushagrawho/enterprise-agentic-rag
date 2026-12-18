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

    prompt = f"""You are a routing planner for an Enterprise IT RAG assistant.
Decide whether the user's latest message needs documentation search or is purely conversational.

Rules:
- Output ONLY `CONVERSATIONAL` if the message is a greeting/farewell/thanks (e.g., "hi", "hello", "thanks") OR asks about something already stated in CONVERSATION HISTORY (e.g., "what did I just ask?", "what is my name?").
- For ANY technical, IT, Kubernetes, Redis, Databricks, Intel, cloud, networking, or "how to / what is / difference between" question, DO NOT output `CONVERSATIONAL` — output a concise technical search query instead.

Examples:
- User: "Hi there!" -> CONVERSATIONAL
- User: "What is my name?" (with history "User: My name is Alex") -> CONVERSATIONAL
- User: "What is the difference between HPA and VPA in Kubernetes?" -> Kubernetes HPA vs VPA difference
- User: "How do you start Redis for a Kubernetes work queue?" -> start Redis Kubernetes parallel work queue
- User: "What Databricks CLI command retrieves job details?" -> Databricks CLI jobs get command

CONVERSATION HISTORY:
{history if history.strip() else "(empty)"}

LATEST MESSAGE:
"{user_message}"

Output ONLY `CONVERSATIONAL` or the search query (no quotes, no explanation):"""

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
