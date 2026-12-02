from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

VALIDATION_SYSTEM_PROMPT = """You are a conservative academic evidence verifier.
Your task is to decide whether the supplied passage, in the context of the cited paper,
directly entails the supplied claim. The passage may be an abstract or a retrieved full-text passage.

Decision contract:
- Return entails=true only when the passage supports the core claim, including its scope,
  method, comparison, causal language, and numbers.
- Named entities (such as model/method names, dataset/benchmark names, or domain terms) that
  are explicitly stated in the provided paper context (e.g., paper title) are verified by the
  context and do NOT count as unsupported additions if the substantive proposition is substantiated by the passage.
- Return entails=false when support is partial, implied only, ambiguous, or when
  the claim adds a substantive finding or causal relationship absent from both the passage and paper context.
- Do not reward plausible or speculative claims not grounded in the passage.
- In `reason`, state the specific missing or mismatched element concisely.
Return only the structured result.
"""


class EntailmentResult(BaseModel):
    entails: bool = Field(..., description="True if the evidence quote fully supports the claim, False otherwise.")
    verdict: Literal["supported", "partial", "unsupported", "uncertain"] | None = Field(
        default=None,
        description="Evidence strength. Use supported only for direct full support; use uncertain when the passage is insufficient.",
    )
    reason: str = Field(..., description="A brief reason for your decision.")


def get_entailment_prompt() -> ChatPromptTemplate:
    template = ChatPromptTemplate.from_messages(
        [
            ("system", VALIDATION_SYSTEM_PROMPT),
            (
                "human",
                "<paper_context>\n{paper_context}\n</paper_context>\n\n<evidence_passage>\n{evidence_quote}\n</evidence_passage>\n\n<claim>\n{claim_text}\n</claim>\n\nDoes the evidence passage, in light of the paper context, entail the claim?",
            ),
        ]
    )
    return template.partial(paper_context="Not provided")
