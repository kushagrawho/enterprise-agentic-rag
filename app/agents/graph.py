import os
import logfire
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from app.agents.nodes.grader import grade_documents_node
from app.agents.nodes.planner import planner_node
from app.agents.nodes.responder import generate_node
from app.agents.nodes.rewriter import rewrite_query_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.state import AgentState

MAX_RETRIEVAL_RETRIES = int(os.getenv("MAX_RETRIEVAL_RETRIES", "2"))


def route_planner(state: AgentState) -> str:
    """Route conversational turns directly to responder; technical turns to retriever."""
    if state.get("current_query") == "CONVERSATIONAL":
        return "responder"
    return "retriever"


def route_after_grading(state: AgentState) -> str:
    """
    Corrective RAG conditional edge:
    - If retrieved docs are relevant -> synthesize answer.
    - If irrelevant and retry budget remains -> rewrite query and re-retrieve.
    - If retry budget is exhausted -> synthesize transparent fallback response.
    """
    grade = state.get("retrieval_grade", "relevant")
    retry_count = int(state.get("retry_count", 0))

    if grade == "relevant":
        return "responder"

    if retry_count < MAX_RETRIEVAL_RETRIES:
        return "rewriter"

    logfire.warn(
        f"Max retrieval retries ({MAX_RETRIEVAL_RETRIES}) reached — proceeding to responder."
    )
    return "responder"


def build_checkpointer():
    """
    Build a persistent LangGraph checkpointer when configured via environment variables,
    falling back gracefully to MemorySaver for local dev and tests.

    Supported backends:
      - SQLite: set CHECKPOINT_SQLITE_PATH (requires langgraph-checkpoint-sqlite)
      - Redis:  set REDIS_URL (requires langgraph-checkpoint-redis)
      - Default: MemorySaver (in-process)
    """
    sqlite_path = os.getenv("CHECKPOINT_SQLITE_PATH")
    if sqlite_path:
        try:
            import sqlite3
            from langgraph.checkpoint.sqlite import SqliteSaver

            conn = sqlite3.connect(sqlite_path, check_same_thread=False)
            logfire.info(f"Using SqliteSaver checkpointer at {sqlite_path}")
            return SqliteSaver(conn)
        except Exception as e:
            logfire.warn(f"SqliteSaver unavailable ({e}); falling back to MemorySaver.")

    redis_url = os.getenv("REDIS_URL")
    if redis_url:
        try:
            from langgraph.checkpoint.redis import RedisSaver

            logfire.info("Using RedisSaver checkpointer.")
            return RedisSaver.from_conn_string(redis_url)
        except Exception as e:
            logfire.warn(f"RedisSaver unavailable ({e}); falling back to MemorySaver.")

    return MemorySaver()


def build_graph(checkpointer=None):
    """Compile and return the Corrective Agentic RAG StateGraph."""
    workflow = StateGraph(AgentState)

    workflow.add_node("planner", planner_node)
    workflow.add_node("retriever", retrieve_node)
    workflow.add_node("grader", grade_documents_node)
    workflow.add_node("rewriter", rewrite_query_node)
    workflow.add_node("responder", generate_node)

    workflow.set_entry_point("planner")

    workflow.add_conditional_edges(
        "planner",
        route_planner,
        {
            "retriever": "retriever",
            "responder": "responder",
        },
    )

    workflow.add_edge("retriever", "grader")

    workflow.add_conditional_edges(
        "grader",
        route_after_grading,
        {
            "responder": "responder",
            "rewriter": "rewriter",
        },
    )

    workflow.add_edge("rewriter", "retriever")
    workflow.add_edge("responder", END)

    active_checkpointer = checkpointer if checkpointer is not None else build_checkpointer()
    return workflow.compile(checkpointer=active_checkpointer)


# Default compiled agent used by FastAPI
rag_agent = build_graph()
