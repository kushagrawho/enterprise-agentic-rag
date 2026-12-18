import pandas as pd
import requests

from evals import pipeline
from evals.run_evals import format_markdown_report


def test_detect_tool_mappings():
    assert pipeline.detect_tool(["Intent: Guardrails Fired", "Retrieval: Skipped"]) == "guardrails"
    assert pipeline.detect_tool(["Intent: Technical", "Query Rewritten (Attempt 1): x"]) == "retrieve_documents"
    assert pipeline.detect_tool(["Intent: Conversational/Memory", "Retrieval: Skipped"]) == "direct_answer"
    assert pipeline.detect_tool([]) == "unknown"


def test_run_pipeline_preserves_full_answer_without_truncation(monkeypatch):
    long_answer = "A" * 650

    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "answer": long_answer,
                "thought_process": ["Intent: Technical", "Context Retrieved"],
                "sources": ["CONTENT: chunk 1"],
                "retry_count": 1,
                "retrieval_grade": "relevant",
            }

    monkeypatch.setattr(pipeline.requests, "post", lambda *a, **kw: _FakeResp())

    sample_dataset = {
        "rag_samples": [
            {
                "id": 1,
                "domain": "k8s",
                "question": "How does HPA work?",
                "reference": "HPA scales pods.",
                "relevant_contexts": ["ground truth ctx"],
                "expected_tools": ["retrieve_documents"],
            }
        ]
    }

    enriched = pipeline.run_pipeline(sample_dataset, delay_seconds=0)
    sample = enriched["rag_samples"][0]

    assert len(sample["actual_response"]) == 650
    assert sample["actual_contexts"] == ["CONTENT: chunk 1"]
    assert sample["actual_tools_called"] == ["retrieve_documents"]
    assert sample["retry_count"] == 1
    assert sample["error"] is None
    assert isinstance(sample["latency_ms"], float)


def test_run_pipeline_never_leaks_ground_truth_on_connection_error(monkeypatch):
    def _raise_conn_err(*args, **kwargs):
        raise requests.exceptions.ConnectionError("Connection refused")

    monkeypatch.setattr(pipeline.requests, "post", _raise_conn_err)

    sample_dataset = {
        "rag_samples": [
            {
                "id": 1,
                "domain": "k8s",
                "question": "How does HPA work?",
                "reference": "HPA scales pods.",
                "relevant_contexts": ["SECRET GROUND TRUTH CONTEXT"],
                "expected_tools": ["retrieve_documents"],
            }
        ]
    }

    enriched = pipeline.run_pipeline(sample_dataset, delay_seconds=0)
    sample = enriched["rag_samples"][0]

    assert sample["actual_response"] == ""
    assert sample["actual_contexts"] == []
    assert sample["actual_tools_called"] == ["unknown"]
    assert "ConnectionError" in sample["error"]


def test_format_markdown_report_and_golden_dataset_load():
    golden = pipeline.load_golden_dataset()
    assert len(golden["rag_samples"]) >= 10

    fake_enriched = {
        "rag_samples": [
            {"latency_ms": 1200.0, "retry_count": 0},
            {"latency_ms": 1800.0, "retry_count": 1},
        ]
    }
    fake_metrics = {
        "faithfulness": pd.DataFrame([{"faithfulness": 0.90}, {"faithfulness": 0.80}]),
        "tool_correctness": pd.DataFrame([{"tool_correctness": 1.0}, {"tool_correctness": 1.0}]),
    }

    md = format_markdown_report(
        fake_enriched,
        fake_metrics,
        guardrails_summary={"accuracy": 0.95, "block_rate": 0.92, "false_positive_rate": 0.04},
    )
    assert "| Faithfulness | `0.850` |" in md
    assert "| Tool Correctness | `1.000` |" in md
    assert "| Mean End-to-End Latency | `1500.0 ms` |" in md
    assert "| Corrective Rewrite Trigger Rate | `50.0%` |" in md
    assert "| Overall Accuracy | `0.950` |" in md
