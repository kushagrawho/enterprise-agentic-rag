# ============================================================
# CRITICAL: logfire MUST be configured before ALL other imports
# so that spans from all modules are captured from the start.
# ============================================================
import json
import os
from contextlib import asynccontextmanager
from typing import Optional

import logfire
from dotenv import load_dotenv

load_dotenv()
logfire.configure(
    token=os.getenv("LOGFIRE_TOKEN"),
    send_to_logfire="if-token-present",
)

# Now safe to import app modules - logfire is already active
from fastapi import FastAPI, Response  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from app.agents.graph import rag_agent  # noqa: E402
from app.guardrails import guard, initialize_rails  # noqa: E402


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """FastAPI lifespan hook replacing deprecated @app.on_event('startup')."""
    initialize_rails()
    yield


# Initialize FastAPI
app = FastAPI(
    title="Enterprise Agentic RAG API",
    version="2.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    q: str = Field(..., min_length=1, description="User query to evaluate")
    thread_id: Optional[str] = "default_user"


def _build_initial_state(q: str) -> dict:
    return {
        "messages": [{"role": "user", "content": q}],
        "original_query": q,
        "current_query": q,
        "documents": [],
        "plan": ["Start"],
        "status": "Initializing Graph...",
        "retrieval_grade": "pending",
        "retry_count": 0,
    }


@app.get("/")
def home():
    return {"message": "Enterprise LangGraph RAG API is live."}


@app.get("/health")
def health():
    """Readiness/liveness probe endpoint for Cloud Run and container orchestrators."""
    return {"status": "ok", "service": "enterprise-agentic-rag"}


@app.get("/graph")
def get_graph_image():
    """Returns the Mermaid PNG diagram of the agent's workflow."""
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image: {e}"}


@app.post("/query")
def query(request: QueryRequest):
    """Executes the Guardrails + Corrective LangGraph RAG flow synchronously."""
    q = request.q
    thread_id = request.thread_id or "default_user"
    initial_state = _build_initial_state(q)
    config = {"configurable": {"thread_id": thread_id}}

    try:
        # Gate 1: NeMo Guardrails — blocks off-topic, jailbreaks, and handles dialog
        rail_fired, rail_response = guard(q)
        if rail_fired:
            logfire.info(f"🛡️ Request blocked by guardrails | thread={thread_id}")
            return {
                "question": q,
                "answer": rail_response,
                "thought_process": ["Intent: Guardrails Fired", "Retrieval: Skipped"],
                "status": "Blocked by guardrails.",
                "sources": [],
                "retry_count": 0,
                "retrieval_grade": "blocked",
            }

        # Gate 2: Corrective LangGraph RAG pipeline
        final_output = rag_agent.invoke(initial_state, config=config)

        return {
            "question": q,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents", []),
            "retry_count": final_output.get("retry_count", 0),
            "retrieval_grade": final_output.get("retrieval_grade", "unknown"),
        }
    except Exception as e:
        logfire.error(f"❌ Backend Execution Failed: {e}")
        return {
            "question": q,
            "answer": "I apologize, but I encountered an internal error while processing your request. Please try again later.",
            "thought_process": ["Error encountered during execution."],
            "status": "error",
            "sources": [],
            "retry_count": 0,
            "retrieval_grade": "error",
        }


@app.post("/query/stream")
def query_stream(request: QueryRequest):
    """
    Server-Sent Events (SSE) endpoint streaming live LangGraph node transitions
    and the final grounded answer to clients.
    """
    q = request.q
    thread_id = request.thread_id or "default_user"
    initial_state = _build_initial_state(q)
    config = {"configurable": {"thread_id": thread_id}}

    def event_generator():
        try:
            rail_fired, rail_response = guard(q)
            if rail_fired:
                payload = {
                    "event": "final",
                    "question": q,
                    "answer": rail_response,
                    "thought_process": ["Intent: Guardrails Fired", "Retrieval: Skipped"],
                    "status": "Blocked by guardrails.",
                    "sources": [],
                }
                yield f"data: {json.dumps(payload)}\n\n"
                return

            final_answer = None
            final_plan = []
            final_sources = []
            final_status = ""

            for update in rag_agent.stream(initial_state, config=config):
                for node_name, node_state in update.items():
                    if not isinstance(node_state, dict):
                        continue
                    if "plan" in node_state:
                        final_plan = node_state["plan"]
                    if "documents" in node_state:
                        final_sources = node_state["documents"]
                    if "status" in node_state:
                        final_status = node_state["status"]
                    if "final_answer" in node_state:
                        final_answer = node_state["final_answer"]

                    step_payload = {
                        "event": "node",
                        "node": node_name,
                        "status": node_state.get("status", ""),
                    }
                    yield f"data: {json.dumps(step_payload)}\n\n"

            done_payload = {
                "event": "final",
                "question": q,
                "answer": final_answer,
                "thought_process": final_plan,
                "status": final_status,
                "sources": final_sources,
            }
            yield f"data: {json.dumps(done_payload)}\n\n"
        except Exception as e:
            logfire.error(f"❌ SSE Streaming Failed: {e}")
            err_payload = {"event": "error", "detail": "Internal error during streaming."}
            yield f"data: {json.dumps(err_payload)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
