import hashlib
import json

import pytest

from scripts.run_phoneme_search_base import PROMPT, baseline_context, failure_feedback
from src.experiments.service import baseline_code


def test_prompt_includes_actual_baseline_identity_specification_code_and_metrics():
    baseline = baseline_context({"accuracy": 0.74})
    assert baseline["name"] == "nearest_centroid"
    assert baseline["specification"]["baseline_type"] == "nearest_centroid"
    assert baseline["code"] == baseline_code("nearest_centroid")
    assert baseline["code_sha256"] == hashlib.sha256(baseline["code"].encode()).hexdigest()
    messages = PROMPT.format_messages(context=json.dumps({"baseline": baseline}))
    assert "nearest_centroid" in messages[1].content
    assert "0.74" in messages[1].content
    assert "failure_stage" in messages[0].content


def test_llm_timeout_does_not_claim_model_execution_or_expose_secrets():
    feedback = failure_feedback(TimeoutError("secret-api-key"), {"stage": "proposal"})
    assert feedback["failure_stage"] == "proposal"
    assert feedback["runner_invoked"] is False
    assert feedback["completed_seeds"] == []
    assert "No candidate was executed" in feedback["interpretation"]
    assert "secret-api-key" not in json.dumps(feedback)


@pytest.mark.parametrize(
    "stage",
    [
        "preflight",
        "runner_execution",
        "protocol_validation",
        "metric_validation",
        "artifact_write",
        "selection_validation",
    ],
)
def test_failure_preserves_stage_without_inventing_fit_or_predict_cause(stage):
    progress = {"stage": stage, "runner_invoked": stage == "runner_execution", "completed_seeds": [11]}
    feedback = failure_feedback(TimeoutError(), progress)
    assert feedback["failure_stage"] == stage
    assert feedback["runner_invoked"] == progress["runner_invoked"]
    assert feedback["completed_seeds"] == [11]
    progress["completed_seeds"].append(23)
    assert feedback["completed_seeds"] == [11]
