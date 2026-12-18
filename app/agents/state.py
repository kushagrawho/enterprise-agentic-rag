from typing import Annotated, List, TypedDict
import operator


class AgentState(TypedDict, total=False):
    # Using Annotated with operator.add ensures that messages
    # are appended to the history rather than replaced.
    messages: Annotated[List[dict], operator.add]
    original_query: str
    current_query: str
    documents: List[str]
    plan: List[str]
    status: str
    final_answer: str
    retrieval_grade: str
    retry_count: int
