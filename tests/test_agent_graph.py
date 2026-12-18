from types import SimpleNamespace
from langgraph.checkpoint.memory import MemorySaver

from app.agents import graph as graph_module
from app.agents.nodes import grader, planner, responder, rewriter, retriever


def _fake_llm_response(text: str):
    return SimpleNamespace(content=text)


def _fake_portkey_response(text: str, cache_status: str = "MISS"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        _raw_response=SimpleNamespace(headers={"x-portkey-cache-status": cache_status}),
    )


def _make_initial_state(q: str) -> dict:
    return {
        "messages": [{"role": "user", "content": q}],
        "original_query": q,
        "current_query": q,
        "documents": [],
        "plan": ["Start"],
        "status": "Initializing...",
        "retrieval_grade": "pending",
        "retry_count": 0,
    }


def test_conversational_query_skips_retrieval_and_grading(monkeypatch):
    retrieve_called = False

    monkeypatch.setattr(
        planner, "_get_llm", lambda: SimpleNamespace(invoke=lambda _: _fake_llm_response("CONVERSATIONAL"))
    )

    def _fail_if_called(*args, **kwargs):
        nonlocal retrieve_called
        retrieve_called = True
        return []

    monkeypatch.setattr(retriever, "search_enterprise_knowledge", _fail_if_called)
    monkeypatch.setattr(
        responder,
        "get_portkey_client",
        lambda: SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kw: _fake_portkey_response("Hello! How can I help?")
                )
            )
        ),
    )

    agent = graph_module.build_graph(checkpointer=MemorySaver())
    out = agent.invoke(_make_initial_state("Hi there!"), config={"configurable": {"thread_id": "t-conv"}})

    assert retrieve_called is False
    assert out["final_answer"] == "Hello! How can I help?"
    assert out["retrieval_grade"] == "skipped"
    assert out["retry_count"] == 0


def test_technical_query_relevant_on_first_pass(monkeypatch):
    monkeypatch.setattr(
        planner,
        "_get_llm",
        lambda: SimpleNamespace(invoke=lambda _: _fake_llm_response("Kubernetes HPA vs VPA")),
    )
    monkeypatch.setattr(
        retriever,
        "search_enterprise_knowledge",
        lambda q, limit=15: [{"content": "HPA scales pod replicas; VPA resizes pod CPU/memory."}],
    )
    monkeypatch.setattr(retriever, "rerank_documents", lambda q, docs, top_n=5: docs[:top_n])
    monkeypatch.setattr(
        grader, "_get_llm", lambda: SimpleNamespace(invoke=lambda _: _fake_llm_response("RELEVANT"))
    )
    monkeypatch.setattr(
        responder,
        "get_portkey_client",
        lambda: SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kw: _fake_portkey_response("HPA scales replicas; VPA resizes pods.", "HIT")
                )
            )
        ),
    )

    agent = graph_module.build_graph(checkpointer=MemorySaver())
    out = agent.invoke(
        _make_initial_state("What is the difference between HPA and VPA?"),
        config={"configurable": {"thread_id": "t-tech"}},
    )

    assert out["retrieval_grade"] == "relevant"
    assert out["retry_count"] == 0
    assert "HPA" in out["final_answer"]
    assert "Cache: Hit ⚡" in out["plan"]


def test_corrective_rag_rewrites_query_and_recovers(monkeypatch):
    search_queries = []
    grader_verdicts = iter(["IRRELEVANT", "RELEVANT"])

    monkeypatch.setattr(
        planner,
        "_get_llm",
        lambda: SimpleNamespace(invoke=lambda _: _fake_llm_response("k8s queue")),
    )

    def _mock_search(q, limit=15):
        search_queries.append(q)
        if len(search_queries) == 1:
            return [{"content": "Unrelated networking overview."}]
        return [{"content": "Run kubectl apply -f redis-pod.yaml to start Redis for the work queue."}]

    monkeypatch.setattr(retriever, "search_enterprise_knowledge", _mock_search)
    monkeypatch.setattr(retriever, "rerank_documents", lambda q, docs, top_n=5: docs[:top_n])
    monkeypatch.setattr(
        grader,
        "_get_llm",
        lambda: SimpleNamespace(invoke=lambda _: _fake_llm_response(next(grader_verdicts))),
    )
    monkeypatch.setattr(
        rewriter,
        "_get_llm",
        lambda: SimpleNamespace(invoke=lambda _: _fake_llm_response("Kubernetes Redis parallel work queue setup")),
    )
    monkeypatch.setattr(
        responder,
        "get_portkey_client",
        lambda: SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kw: _fake_portkey_response("Apply redis-pod.yaml and redis-service.yaml.")
                )
            )
        ),
    )

    agent = graph_module.build_graph(checkpointer=MemorySaver())
    out = agent.invoke(
        _make_initial_state("How do I start the k8s work queue?"),
        config={"configurable": {"thread_id": "t-retry"}},
    )

    assert len(search_queries) == 2
    assert search_queries[1] == "Kubernetes Redis parallel work queue setup"
    assert out["retry_count"] == 1
    assert out["retrieval_grade"] == "relevant"
    assert any("Query Rewritten (Attempt 1)" in step for step in out["plan"])


def test_corrective_rag_stops_at_max_retries(monkeypatch):
    search_calls = 0

    monkeypatch.setattr(
        planner, "_get_llm", lambda: SimpleNamespace(invoke=lambda _: _fake_llm_response("obscure topic"))
    )

    def _mock_empty_search(q, limit=15):
        nonlocal search_calls
        search_calls += 1
        return []

    monkeypatch.setattr(retriever, "search_enterprise_knowledge", _mock_empty_search)
    monkeypatch.setattr(retriever, "rerank_documents", lambda q, docs, top_n=5: docs[:top_n])
    monkeypatch.setattr(
        rewriter,
        "_get_llm",
        lambda: SimpleNamespace(invoke=lambda _: _fake_llm_response("refined obscure topic")),
    )
    monkeypatch.setattr(
        responder,
        "get_portkey_client",
        lambda: SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kw: _fake_portkey_response("The provided documentation does not cover this.")
                )
            )
        ),
    )

    agent = graph_module.build_graph(checkpointer=MemorySaver())
    out = agent.invoke(
        _make_initial_state("Tell me about an undocumented proprietary flag"),
        config={"configurable": {"thread_id": "t-max"}},
    )

    # Initial attempt + MAX_RETRIEVAL_RETRIES (2) = 3 total searches
    assert search_calls == graph_module.MAX_RETRIEVAL_RETRIES + 1
    assert out["retry_count"] == graph_module.MAX_RETRIEVAL_RETRIES
    assert out["retrieval_grade"] == "irrelevant"
    assert "does not cover" in out["final_answer"]


def test_grader_empty_documents_short_circuits_without_llm(monkeypatch):
    def _boom():
        raise AssertionError("LLM should not be called when documents list is empty")

    monkeypatch.setattr(grader, "_get_llm", _boom)
    res = grader.grade_documents_node(
        {"original_query": "test", "current_query": "test", "documents": [], "plan": []}
    )
    assert res["retrieval_grade"] == "irrelevant"
