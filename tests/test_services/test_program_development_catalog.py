"""Development catalog registration must never manufacture a holdout."""

import pytest
from pydantic import ValidationError

from src.experiments.schemas import DevelopmentDataset
from src.research_programs.schemas import ProgramRequest, RegisterDataset
from tests.test_services.test_research_programs import setup_program


@pytest.mark.parametrize("allow", [False, True])
def test_holdout_policy_does_not_change_evidence_policy(allow):
    request = ProgramRequest(
        objective="Study evidence-grounded numeric classification",
        scope="Training-only development experiments",
        exploration_only=True,
        allow_exploratory=allow,
    )
    assert request.allow_exploratory is allow


def test_development_catalog_roundtrip_and_confirmation_rejection(postgres_test_url):
    repo, program, spec, _, _, _ = setup_program(postgres_test_url, exploration_only=True)
    data = spec.dataset.model_dump(mode="json")
    data.pop("test")
    request = RegisterDataset.model_validate({"dataset": data})
    assert isinstance(request.dataset, DevelopmentDataset)
    registered = repo.register_dataset(program["project_id"], request.dataset)
    assert repo.register_dataset(program["project_id"], request.dataset) == registered
    dataset_id = registered["dataset_id"]
    catalog = {item["dataset_id"]: item for item in repo.catalog(program["project_id"])}
    assert catalog[dataset_id]["holdout_available"] is False
    assert repo.dataset(program["project_id"], dataset_id) == data
    with pytest.raises(ValueError, match="no confirmation holdout"):
        repo.dataset(program["project_id"], dataset_id, program_id=program["program_id"])
    lease = repo.claim()
    with pytest.raises(ValueError, match="no confirmation holdout"):
        repo.reserve_holdout(lease, dataset_id)
    repo.save(lease, release=True)
    changed = request.dataset.model_copy(update={"version": "development-v2"})
    assert repo.register_dataset(program["project_id"], changed) != registered


def test_invalid_full_dataset_cannot_fall_back_to_development(postgres_test_url):
    _, _, spec, _, _, _ = setup_program(postgres_test_url)
    data = spec.dataset.model_dump(mode="json")
    data["test"] = []
    with pytest.raises(ValidationError):
        RegisterDataset.model_validate({"dataset": data})
