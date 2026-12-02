from typing import Any

from src.experiments.evaluation import baseline_predictions, classification_diagnostics, get_baseline_specification
from src.experiments.schemas import Sample


async def run_baseline_development_v2(
    dataset_values: dict,
    *,
    baseline_type: str = "nearest_centroid",
    runner: Any = None,
    fit_timeout: int = 60,
    predict_timeout: int = 30,
    probe_budget: float = 15.0,
) -> dict:
    """Execute run baseline development v2."""
    from src.experiments.baselines import baseline_code
    from src.experiments.runner import DockerRunner

    train = [Sample(**r) for r in dataset_values["train"]]
    validation = [Sample(**r) for r in dataset_values["validation"]]
    classes = {r.label for r in train}

    runner = runner or DockerRunner(runtime_profile="cpu_ml")
    image_id = await runner.resolve_image()

    code = baseline_code(baseline_type)
    train_x = [r.features for r in train]
    train_y = [r.label for r in train]
    eval_x = [r.features for r in validation]

    output = await runner.run(
        code=code,
        train_x=train_x,
        train_y=train_y,
        eval_x=eval_x,
        seed=42,
        image_id=image_id,
        timeout_seconds=fit_timeout + predict_timeout + int(probe_budget) + 10,
        fit_timeout=fit_timeout,
        predict_timeout=predict_timeout,
        probe_budget=probe_budget,
    )

    if output.get("protocol_status") != "passed":
        raise RuntimeError(
            f"Baseline protocol check failed ({output.get('protocol_status')}): {output.get('protocol_reason')}"
        )

    predictions = output["predictions"]
    diagnostics = classification_diagnostics(predictions, validation, classes)

    return {
        "baseline_type": baseline_type,
        "baseline_specification": get_baseline_specification(baseline_type),
        "dataset_name": dataset_values.get("name", ""),
        "dataset_version": dataset_values.get("version", ""),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "classes": sorted(classes),
        "validation_metrics": diagnostics,
        "image_id": image_id,
        "fit_seconds": output.get("fit_seconds"),
        "predict_seconds": output.get("predict_seconds"),
        "runtime_profile": "cpu_ml",
        "protocol_status": output.get("protocol_status"),
    }


def run_baseline_development(dataset_values: dict, *, baseline_type: str = "nearest_centroid") -> dict:
    """Compute deterministic baseline metrics on train → validation.

    Returns a structured result compatible with the program state format.
    The result is fully reproducible: same dataset + baseline_type always
    yields the same numbers.
    """
    train = [Sample(**r) for r in dataset_values["train"]]
    validation = [Sample(**r) for r in dataset_values["validation"]]
    classes = {r.label for r in train}

    predictions = baseline_predictions(train, validation, baseline_type)
    diagnostics = classification_diagnostics(predictions, validation, classes)

    return {
        "baseline_type": baseline_type,
        "baseline_specification": get_baseline_specification(baseline_type),
        "dataset_name": dataset_values.get("name", ""),
        "dataset_version": dataset_values.get("version", ""),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "classes": sorted(classes),
        "validation_metrics": diagnostics,
    }
