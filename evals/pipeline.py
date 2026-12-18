"""
Phase 1 — Live Pipeline.
Calls the running FastAPI /query endpoint for each golden sample.
Captures full actual_response (no destructive truncation), actual_contexts
(without ground-truth leakage on error), latency_ms, and actual_tools_called.
"""

import copy
import json
import os
import time
import logfire
import requests

API_URL = os.getenv("EVAL_API_URL", "http://localhost:8000/query")
DELAY_BETWEEN_CALLS = float(os.getenv("EVAL_DELAY_SECONDS", "10"))
REQUEST_TIMEOUT = int(os.getenv("EVAL_REQUEST_TIMEOUT", "120"))


def detect_tool(thought_process: list) -> str:
    """
    Maps the thought_process list from /query response to a tool name.
    Planner sets:  'Intent: Technical' + 'Search Term: ...' -> retrieve_documents
                   'Intent: Conversational/Memory'          -> direct_answer
    main.py sets:  'Intent: Guardrails Fired'               -> guardrails
    """
    joined = " ".join(str(step) for step in (thought_process or [])).lower()
    if "guardrails fired" in joined:
        return "guardrails"
    if (
        "intent: technical" in joined
        or "search term:" in joined
        or "context retrieved" in joined
        or "query rewritten" in joined
    ):
        return "retrieve_documents"
    if "conversational" in joined or "memory" in joined:
        return "direct_answer"
    return "unknown"


def run_pipeline(
    golden_dataset: dict,
    progress_callback=None,
    api_url: str | None = None,
    delay_seconds: float | None = None,
) -> dict:
    """
    Enriches each rag_sample in golden_dataset with live API results.
    Returns a deep copy with actual_response, actual_contexts,
    actual_tools_called, latency_ms, and error populated.
    """
    dataset = copy.deepcopy(golden_dataset)
    samples = dataset["rag_samples"]
    n = len(samples)
    target_url = api_url or API_URL
    delay = DELAY_BETWEEN_CALLS if delay_seconds is None else delay_seconds

    with logfire.span("🚀 Eval Phase 1 — Live Pipeline", total_samples=n):
        for i, sample in enumerate(samples):
            question = sample["question"]

            if progress_callback:
                progress_callback(i, n, question, "calling")

            with logfire.span(
                f"📤 Live Query {i + 1}/{n}",
                question=question[:80],
                domain=sample.get("domain", ""),
            ):
                t0 = time.perf_counter()
                try:
                    resp = requests.post(
                        target_url,
                        json={"q": question, "thread_id": f"eval_run_{i}"},
                        timeout=REQUEST_TIMEOUT,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

                    raw_answer = data.get("answer") or ""
                    thought_process = data.get("thought_process") or []
                    sources = data.get("sources") or []

                    # Preserve full answer so RAGAS faithfulness/relevancy aren't distorted
                    sample["actual_response"] = raw_answer
                    sample["actual_contexts"] = sources[:5]
                    sample["actual_tools_called"] = [detect_tool(thought_process)]
                    sample["retry_count"] = data.get("retry_count", 0)
                    sample["retrieval_grade"] = data.get("retrieval_grade", "unknown")
                    sample["latency_ms"] = latency_ms
                    sample["error"] = None

                    logfire.info(
                        "✅ Response captured",
                        tool=sample["actual_tools_called"][0],
                        response_chars=len(raw_answer),
                        context_chunks=len(sources),
                        latency_ms=latency_ms,
                    )

                except requests.exceptions.ConnectionError as e:
                    logfire.error("❌ Cannot reach FastAPI — is the app running on :8000?")
                    sample["actual_response"] = ""
                    # Never fall back to ground-truth relevant_contexts on failure
                    sample["actual_contexts"] = []
                    sample["actual_tools_called"] = ["unknown"]
                    sample["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                    sample["error"] = f"ConnectionError: {e}"

                except Exception as e:
                    logfire.error(f"❌ Query failed: {e}")
                    sample["actual_response"] = ""
                    sample["actual_contexts"] = []
                    sample["actual_tools_called"] = ["unknown"]
                    sample["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                    sample["error"] = str(e)

            if progress_callback:
                progress_callback(i, n, question, "done", sample["actual_response"])

            if i < n - 1 and delay > 0:
                time.sleep(delay)

    return dataset


def save_results(dataset: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)


def load_golden_dataset() -> dict:
    golden_path = os.path.join(os.path.dirname(__file__), "golden_dataset.json")
    with open(golden_path, encoding="utf-8") as f:
        return json.load(f)
