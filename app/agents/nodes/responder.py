import logfire
from app.agents.state import AgentState
from app.gateway import extract_cache_status, get_portkey_client


def build_synthesis_prompt(state: AgentState) -> str:
    """Build the grounded synthesis prompt from state (shared by sync and streaming paths)."""
    query = state.get("current_query", "")
    retrieval_grade = state.get("retrieval_grade", "relevant")

    history_str = ""
    for msg in state.get("messages", [])[:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    user_msg = (
        state["messages"][-1]["content"]
        if state.get("messages")
        else state.get("original_query", query)
    )

    if query == "CONVERSATIONAL":
        return f"""
        You are a friendly and helpful Enterprise AI Assistant.
        Answer the user's latest message using the CONVERSATION HISTORY below.

        CONVERSATION HISTORY:
        {history_str}

        LATEST MESSAGE:
        "{user_msg}"
        """

    max_context_chars = 25000
    full_context = ""

    for doc in state.get("documents", []):
        if len(full_context) + len(doc) < max_context_chars:
            full_context += doc + "\n\n"
        else:
            logfire.warning("Context truncated to fit Groq TPM limits.")
            break

    grounding_note = (
        "NOTE: Automated relevance grading found limited matching documentation even after query refinement. "
        "Only state facts directly supported by the TECHNICAL CONTEXT below; explicitly say what is missing rather than guessing."
        if retrieval_grade == "irrelevant"
        else "Answer the question accurately and concisely using ONLY the TECHNICAL CONTEXT provided. If a detail is not in the context, say so."
    )

    return f"""
    You are a Senior Technical Architect.
    {grounding_note}

    TECHNICAL CONTEXT:
    {full_context}

    CONVERSATION HISTORY:
    {history_str}

    USER QUESTION:
    "{user_msg}"
    """


def generate_node(state: AgentState):
    """
    Synthesizes a response using both Documentation Context AND Conversation History.
    Uses the native Portkey client so we can inspect x-portkey-cache-status headers.
    """
    query = state.get("current_query", "")
    plan = list(state.get("plan") or [])

    if query == "CONVERSATIONAL":
        logfire.info("Generating conversational response using memory.")
    else:
        logfire.info("Generating technical RAG response.")

    prompt = build_synthesis_prompt(state)

    with logfire.span("✍️ LLM Synthesis"):
        try:
            client = get_portkey_client()
            response = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            content = response.choices[0].message.content
            cache_status = extract_cache_status(response)
            is_cache_hit = cache_status == "HIT"

            if is_cache_hit:
                logfire.info("⚡ Gateway Cache Hit — response served from Portkey cache.")
                plan_update = plan + ["Cache: Hit ⚡"]
                status = "Cache hit — instant response."
            else:
                logfire.info("✅ Response synthesised via LLM.")
                plan_update = plan
                status = "Response generated."

            return {
                "final_answer": content,
                "status": status,
                "plan": plan_update,
                "messages": [{"role": "assistant", "content": content}],
            }

        except Exception as e:
            logfire.error(f"LLM Generation failed: {e}")
            raise e
