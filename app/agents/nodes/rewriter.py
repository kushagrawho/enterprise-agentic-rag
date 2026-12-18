import logfire
from app.agents.state import AgentState
from app.gateway import get_langchain_llm

_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = get_langchain_llm(feature="rewriter")
    return _llm


def rewrite_query_node(state: AgentState):
    """
    Rewrites an underperforming search query into a sharper technical query
    for a follow-up retrieval pass.
    """
    original_query = state.get("original_query") or state.get("current_query", "")
    failed_query = state.get("current_query", "")
    next_retry = int(state.get("retry_count", 0)) + 1
    plan = list(state.get("plan") or [])

    prompt = f"""
    You are a technical search query optimizer for enterprise IT documentation
    (Kubernetes, Intel hardware, Databricks, and Networking).

    The previous search query failed to retrieve relevant documentation chunks.
    Rewrite it into a clearer, keyword-rich technical search query:
    - Expand ambiguous acronyms or shorthand.
    - Focus on concrete technical entities, commands, or component names.
    - Keep it concise (under 20 words).

    ORIGINAL USER QUESTION: "{original_query}"
    PREVIOUS FAILED QUERY: "{failed_query}"

    Output ONLY the improved search query, with no explanation or quotes.
    """

    with logfire.span("🔄 Query Rewrite", attempt=next_retry):
        try:
            rewritten = _get_llm().invoke(prompt).content.strip().strip('"').strip("'")
            if not rewritten:
                rewritten = original_query
            logfire.info(f"Rewritten query (attempt {next_retry}): {rewritten}")
        except Exception as e:
            logfire.error(f"Query rewrite failed, falling back to original query: {e}")
            rewritten = original_query

    return {
        "current_query": rewritten,
        "retry_count": next_retry,
        "status": f"Retrying search (attempt {next_retry}): {rewritten}",
        "plan": plan + [f"Query Rewritten (Attempt {next_retry}): {rewritten}"],
    }
