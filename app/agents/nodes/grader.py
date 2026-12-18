import logfire
from app.agents.state import AgentState
from app.gateway import get_langchain_llm

_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = get_langchain_llm(feature="grader")
    return _llm


def grade_documents_node(state: AgentState):
    """
    Corrective RAG (CRAG) document grader.
    Evaluates whether the retrieved & reranked chunks are actually relevant to
    the user's question before synthesis. If not, routes to the query rewriter.
    """
    documents = state.get("documents") or []
    question = state.get("original_query") or state.get("current_query", "")
    plan = list(state.get("plan") or [])

    # Fast short-circuit: no documents means retrieval definitely failed
    if not documents:
        logfire.warn("⚠️ Grader: No documents retrieved — marking irrelevant.")
        return {
            "retrieval_grade": "irrelevant",
            "status": "No relevant documents found. Preparing query rewrite...",
            "plan": plan + ["Grader: No Context Found"],
        }

    # Keep prompt compact so grading stays fast and cheap
    snippet_block = "\n\n".join(doc[:600] for doc in documents[:5])
    prompt = f"""
    You are a strict retrieval relevance grader for an enterprise technical RAG system.
    Determine whether the RETRIEVED CONTEXT contains useful factual information
    to answer the USER QUESTION.

    USER QUESTION:
    "{question}"

    RETRIEVED CONTEXT:
    {snippet_block}

    Rules:
    - Output ONLY 'RELEVANT' if at least one chunk directly helps answer the question.
    - Output ONLY 'IRRELEVANT' if the chunks are off-topic, too vague, or missing the key facts.
    """

    with logfire.span("🧪 Document Relevance Grader", doc_count=len(documents)):
        try:
            verdict = _get_llm().invoke(prompt).content.strip().upper()
            is_relevant = "IRRELEVANT" not in verdict and "RELEVANT" in verdict
            grade = "relevant" if is_relevant else "irrelevant"
            logfire.info(f"Grader verdict: {grade}", raw_verdict=verdict)
        except Exception as e:
            # Fail open on grader error so valid retrieved context is not discarded
            logfire.error(f"Grader LLM call failed, failing open to relevant: {e}")
            grade = "relevant"

    if grade == "relevant":
        return {
            "retrieval_grade": "relevant",
            "status": "Retrieved context verified as relevant.",
            "plan": plan + ["Grader: Context Relevant"],
        }

    return {
        "retrieval_grade": "irrelevant",
        "status": "Retrieved context insufficient. Refining search query...",
        "plan": plan + ["Grader: Context Insufficient"],
    }
