"""Prepare and initialize Step 5 autonomous campaign:
- Clean project prj_gas_auto_20260912_202000
- Register UCI 270 dataset
- Save mission.json, metadata.json, git_diff.patch, idempotency_key.txt
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import get_settings
from src.experiments.schemas import Dataset
from src.research_programs.repository import ProgramRepository
from src.research_programs.schemas import ProgramRequest

TIMESTAMP = "20260912_205000"
PROJECT_ID = f"prj_gas_auto_{TIMESTAMP}"
IDEMPOTENCY_KEY = f"gas-ablation-auto-3cycle-{TIMESTAMP}"
OUT_DIR = Path(f"data/research/gas_campaign_auto_{TIMESTAMP}")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Ensure Project in ws_projects
settings = get_settings()
db_url = settings.product_database_url or settings.database_url
repo = ProgramRepository(db_url)

from datetime import UTC, datetime

from sqlalchemy import text

from src.db.session import session_scope

now_iso = datetime.now(UTC).isoformat()
with session_scope(db_url) as session:
    # Ensure campaign_lead actor exists
    session.execute(
        text(
            "INSERT INTO ws_actors (actor_id, display_name, actor_type, created_at, updated_at) "
            "VALUES (:actor_id, :display_name, 'researcher', :now, :now) "
            "ON CONFLICT (actor_id) DO NOTHING"
        ),
        {"actor_id": "campaign_lead", "display_name": "campaign_lead", "now": now_iso},
    )
    # Insert project
    session.execute(
        text(
            "INSERT INTO ws_projects (project_id, name, description, owner_id, created_at, updated_at) "
            "VALUES (:project_id, :name, :description, :owner_id, :now, :now) "
            "ON CONFLICT (project_id) DO NOTHING"
        ),
        {
            "project_id": PROJECT_ID,
            "name": "Autonomous Gas Sensor Drift Discovery - Ablation & Incumbent Tracking",
            "description": "Clean slate evaluation with controlled ablation and incumbent tracking",
            "owner_id": "campaign_lead",
            "now": now_iso,
        },
    )
    session.execute(
        text(
            "INSERT INTO ws_project_memberships (project_id, actor_id, project_role, created_at) "
            "VALUES (:project_id, :actor_id, 'owner', :now) "
            "ON CONFLICT DO NOTHING"
        ),
        {"project_id": PROJECT_ID, "actor_id": "campaign_lead", "now": now_iso},
    )

# 2. Register Dataset
raw_reg = json.loads(Path("data/research/gas_sensor_drift/dataset_registration.json").read_text(encoding="utf-8"))
dataset = Dataset.model_validate(raw_reg["dataset"])
reg_res = repo.register_dataset(PROJECT_ID, dataset)
dataset_id = reg_res["dataset_id"]
print(f"✅ Registered Dataset for {PROJECT_ID}: {dataset_id}")

# 2. Mission Configuration
mission_dict = {
    "objective": (
        "Nghiên cứu cách cải thiện phân loại khí khi phân phối dữ liệu cảm biến thay đổi theo thời gian trên UCI 270. "
        "Chỉ huấn luyện bằng batch 1–3; dùng batch 4–7 để phát triển và so sánh với baseline đã đăng ký và mô hình tốt nhất (incumbent). "
        "Không dùng thống kê của cả lô đánh giá để thích nghi mô hình. "
        "Tự tìm tài liệu, đề xuất giả thuyết, thiết kế phép thử đối chứng (ablation), thực nghiệm và điều chỉnh hướng dựa trên bằng chứng định lượng. "
        "Không truy cập batch 8–10 trong campaign này."
    ),
    "scope": (
        "Sử dụng giao thức UCI 270 temporal drift protocol. "
        "Chỉ huấn luyện trên batch 1–3; dùng batch 4–7 để phát triển và so sánh với baseline đã đăng ký và mô hình incumbent. "
        "Không dùng thống kê của cả lô đánh giá để thích nghi mô hình. "
        "Tự tìm tài liệu, đề xuất giả thuyết, thiết kế phép thử đối chứng (ablation), thực nghiệm và điều chỉnh hướng dựa trên bằng chứng định lượng. "
        "Không truy cập batch 8–10 trong campaign này."
    ),
    "baseline": "nearest_centroid",
    "baseline_dataset_id": dataset_id,
    "experiment_schema_version": "classification_split",
    "runtime_profile": "cpu_ml",
    "candidate_interface": "fit_predict_split",
    "literature_domain_terms": [
        "gas sensor",
        "gas sensors",
        "electronic nose",
        "sensor drift",
    ],
    "completion_policy": "budget",
    "max_questions": 3,
    "experiments_per_question": 2,
    "max_experiments": 3,
    "experiment_rounds": 3,
    "min_improvement": 0.02,
    "max_advisor_calls": 30,
    "max_days": 2,
    "continue_on_failure": True,
    "allow_exploratory": True,
    "exploration_only": True,
    "max_literature_retries": 2,
    "literature_min_embedding_score": 0.28,
    "literature_required_supporting": 1,
    "fit_timeout_seconds": 60,
    "predict_timeout_seconds": 30,
    "probe_timeout_seconds": 15,
}

# Validate with Pydantic
req = ProgramRequest.model_validate(mission_dict)
mission_file = OUT_DIR / "mission.json"
mission_file.write_text(json.dumps(req.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")
print(f"✅ Wrote mission to {mission_file}")

# 3. Idempotency key
(OUT_DIR / "idempotency_key.txt").write_text(IDEMPOTENCY_KEY + "\n", encoding="utf-8")

# 4. Git diff patch
git_diff = subprocess.check_output(["git", "diff", "HEAD"], text=True)
(OUT_DIR / "git_diff.patch").write_text(git_diff, encoding="utf-8")

git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

# 5. Metadata
metadata = {
    "created_at": "2026-09-12T20:20:00+07:00",
    "project_id": PROJECT_ID,
    "dataset_id": dataset_id,
    "git_commit": git_commit,
    "docker_image_id": "sha256:59593d7e36edde793af35734c5e29cc3a2aa286ec1706296b322c871d96db7cb",
    "docker_image_tag": "axiom-ml-sandbox:latest",
    "runtime_profile": "cpu_ml",
    "candidate_interface": "fit_predict_split",
    "schema_version": "classification_split",
    "objective_mode": "clean_slate_ablation_and_incumbent_tracking",
    "holdout_protection": "batches 8-10 untouched (exploration_only=True)",
    "idempotency_key": IDEMPOTENCY_KEY,
}
(OUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(f"✅ Setup complete for campaign: {PROJECT_ID}")
print(
    f"   Launch command: python scripts/launch_and_monitor_campaign.py launch --project-id {PROJECT_ID} --mission-file {mission_file} --idempotency-key {IDEMPOTENCY_KEY} --duration 3600"
)
