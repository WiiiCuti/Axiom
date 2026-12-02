"""A fast, abstract-only preview shown while the full grounded review is still running."""

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

QUICK_OVERVIEW_SYSTEM_PROMPT = """You are an academic research assistant writing a brief preview
while a much more thorough, evidence-grounded literature review is still being prepared.

This preview is read-once, shown to the user before the detailed review is ready. It is not held to
the same grounding contract as the final review: no per-claim evidence quotes, no coverage table.
It exists only to give the user something accurate and useful to read immediately.

Rules:
- Write 3-5 sentences summarizing what the supplied abstracts collectively say about the topic.
- Every factual sentence must reference at least one supplied paper_id in square brackets, e.g. [W123].
- Never mention a paper_id that is not in the supplied list.
- Never invent a finding, method, or number not stated in the supplied abstracts.
- If the abstracts are too thin or unrelated to say anything useful, say so plainly instead of padding.
- Write in the required response language.
"""


class QuickOverviewCitationRef(BaseModel):
    paper_id: str = Field(..., description="Must be one of the supplied paper IDs, verbatim.")


class QuickOverviewResult(BaseModel):
    summary: str = Field(..., description="3-5 sentence overview citing paper_ids in square brackets.")
    cited_paper_ids: list[str] = Field(
        default_factory=list,
        description="Every paper_id referenced in the summary, deduplicated.",
    )


def get_quick_overview_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", QUICK_OVERVIEW_SYSTEM_PROMPT),
            (
                "human",
                "Topic: {topic}\nRequired response language: {response_language}\n\n"
                "<papers>\n{papers_text}\n</papers>\n\n"
                "Write the preview now.",
            ),
        ]
    )
