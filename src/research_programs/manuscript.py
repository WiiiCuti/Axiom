"""Manuscript-style report synthesis.

Structure, tables and mandatory limitations are produced by code from a structured
evidence pack; an optional writer (LLM) supplies prose only. Every prose sentence is
validated in code against the pack: numbers must match pack values, citations must
exist in the pack, and comparative sentences in Results/Conclusion must cite a trial.
Failing sentences are removed and listed in the validation summary.

Only registered development metadata (counts, feature dimensions) and development
trial metrics are used; confirmation/holdout/final-test data are never read.
"""

import asyncio
import math
import re

from src.research_programs import campaign, citation_support, facts, premise, prose_attribution, rigor, stats
from src.research_programs.literature_outcome import screening_evidence

PROSE_SECTIONS = (
    "abstract",
    "introduction",
    "related_work",
    "methods",
    "results",
    "ablation",
    "limitations",
    "conclusion",
)
# Comparative sentences need a trial citation in every prose section (related work may cite a paper instead).
COMPARATIVE_SECTIONS = frozenset(PROSE_SECTIONS)

HEADINGS = {
    "en": {
        "abstract": "Abstract",
        "introduction": "Introduction",
        "related_work": "Related Work",
        "methods": "Methods",
        "results": "Results",
        "ablation": "Ablation",
        "limitations": "Limitations",
        "conclusion": "Conclusion",
    },
    "vi": {
        "abstract": "Tóm tắt",
        "introduction": "Giới thiệu",
        "related_work": "Các công trình liên quan",
        "methods": "Phương pháp",
        "results": "Kết quả",
        "ablation": "Phân tích loại bỏ (Ablation)",
        "limitations": "Hạn chế",
        "conclusion": "Kết luận",
    },
}

TEXT = {
    "en": {
        "no_final_test": "No final-test or holdout evaluation was performed; all figures are development-data results.",
        "dataset_sample": (
            "Sample size: n = {n} datasets, a small convenience sample; cross-dataset tests treat each dataset "
            "as one unit (seeds and folds are not independent datasets). Training splits are capped at "
            "5000 rows by the dataset contract (registered sources use a stratified subsample).{tested}"
        ),
        "no_cross_test": " No cross-dataset statistical test was performed.",
        "exploratory": "This is an exploratory study",
        "unmet": "Rigor requirement not met",
        "rigor_met": "All configured rigor requirements were met.",
        "partial": "This is a partial report: the program was blocked ({reason}) before completion.",
        "no_dataset_for_reframed_question": "The reframed question could not be studied empirically: its assessed "
        "literature allowed an exploratory study, but no registered dataset is available for it.",
        "no_lit": "No supporting or direct papers were assessed for this program.",
        "no_target_dataset_paper": "No assessed paper reported results on the target dataset: the {n} supporting "
        "paper(s) study the same method or property on other datasets or theoretically (evidence scope: other "
        "dataset), so they inform the {qtype} question but do not report results on the dataset studied here.",
        "scope_other": "other dataset",
        "scope_target": "target dataset",
        "no_trials": "No valid trials were recorded.",
        "no_ablation": "No ablation or sensitivity trial was recorded.",
        "table": "| Trial | Method family | Kind | Seeds/folds | Metric | Mean | Std | Δ vs baseline | Status |",
        "baseline_row": "Registered baseline",
        "dataset": "Dataset {name} (version {version}): {train} training rows, {val} validation rows, {feat} features (registered development metadata only).",
        "protocol": "Evaluation protocol: models are fit on the training split only and scored on the development validation split; metric {metric}; seeds/folds per trial: {seeds}.",
        "models": "Models: {models}. Baseline: {baseline}.",
        "seeds_label": "seeds/folds per trial",
        "removed": "{n} prose sentence(s) failed validation and were removed (see report.validation).",
        "ablation_table": "| Ablation trial | Control trial | Manipulated factor | Mean | Std | Control mean | Δ vs control | Δ vs baseline | Status |",
        "stats_table": "| Comparison (A − B) | Unit | n | Mean diff | 95% CI | Test | p | Sign-flip p |",
        "no_stats": "No statistical test was performed: no paired per-fold or per-seed development scores were available.",
        "stats_caveat": "Paired comparisons use development training-split CV folds or shared seeds only; fold-based tests treat folds as independent and are optimistic.",
        "deterministic": "Trials {ids} are deterministic under seeds (identical per-seed scores); seed repetition does not measure their variability.",
        "confounded": "Ablation {id} differs from its control {c} in more than the declared factor ({what}); its Δ vs control is not attributable to that factor alone.",
        "control_other_dataset": "{c} (other dataset; no Δ)",
        "facts_head": "Code-derived facts (from the executed source of each trial's selected round):",
        "search_yes": "hyperparameter search {methods} over {grid}",
        "search_no": "no hyperparameter search",
        "cv_code_yes": "internal cross-validation in code",
        "cv_code_no": "no cross-validation inside the trial code",
        "cv_eval": "{k}-fold stratified CV on the training split (mean {mean})",
        "cv_none": "no k-fold CV evaluation",
        "preproc": "preprocessing: {steps}",
        "params": "estimator parameters set in code: {params}",
        "seed_beh": "seed behaviour: {b}",
        "control": "control trial: {c}",
        "origin_requirement": "design planned by the program from its default template for outstanding mission work "
        "({item}), not proposed by the advisor",
        "abstract_label": "Abstract excerpt",
        "no_abstract": "(no abstract stored)",
        "premise_head": "Premise assessment",
        "premise_status_questionable": "questionable",
        "premise_status_ill_posed": "ill-posed",
        "premise_intro": 'The original objective ("{objective}") was assessed as {status} before any experiment: {why}',
        "premise_implication": "implication",
        "premise_results": "Known theoretical results stated by the premise check:",
        "premise_found": "Retrieved papers whose abstract states such a result:",
        "premise_not_found": "The stated result is not confirmed by retrieved literature: no retrieved paper was validated as a theoretical paper stating it (premise searches: {queries}); it is background knowledge of the advisor.",
        "premise_reframe": "Reframed question studied instead: {reframe} Link to the stated result(s): {link}",
        "premise_flags": "Extracted literature claims flagged as conflicting with a stated result (kept, not deleted):",
        "premise_result": "result",
        "premise_limit": "Premise: the original objective was assessed as {status}; the study addresses a reframed question. Supporting literature for the stated result(s): {support}. Claims flagged as conflicting with it: {flags}.",
        "premise_unverified": "not confirmed by retrieved literature (advisor background knowledge)",
        "premise_degraded_limit": "Premise: the premise check did not return a valid assessment, so the premise is recorded as questionable without a stated result; the objective was studied as posed.",
        "no_within_stats": "No within-dataset paired test was performed (no paired per-fold or per-seed development scores); the cross-dataset test is reported separately.",
    },
    "vi": {
        "no_final_test": "Không thực hiện đánh giá trên tập kiểm tra cuối (final test/holdout); mọi số liệu là kết quả trên dữ liệu phát triển.",
        "dataset_sample": (
            "Cỡ mẫu: n = {n} tập dữ liệu, một mẫu thuận tiện nhỏ; kiểm định liên tập dữ liệu coi mỗi tập dữ liệu "
            "là một đơn vị (seed và fold không phải tập dữ liệu độc lập). Tập huấn luyện bị giới hạn "
            "5000 dòng theo hợp đồng dữ liệu (nguồn đăng ký dùng lấy mẫu con phân tầng).{tested}"
        ),
        "no_cross_test": " Không thực hiện kiểm định thống kê liên tập dữ liệu.",
        "exploratory": "Đây là nghiên cứu thăm dò",
        "unmet": "Chưa đạt yêu cầu chặt chẽ",
        "rigor_met": "Mọi yêu cầu chặt chẽ đã cấu hình đều đạt.",
        "partial": "Đây là báo cáo một phần: chương trình bị chặn ({reason}) trước khi hoàn tất.",
        "no_dataset_for_reframed_question": "Không thể nghiên cứu thực nghiệm câu hỏi đã điều chỉnh: tài liệu đã đánh "
        "giá cho phép nghiên cứu thăm dò, nhưng không có bộ dữ liệu đã đăng ký nào cho câu hỏi này.",
        "no_lit": "Không có bài báo hỗ trợ hoặc trực tiếp nào được đánh giá cho chương trình này.",
        "no_trials": "Không có thử nghiệm hợp lệ nào được ghi nhận.",
        "no_ablation": "Không có thử nghiệm ablation/độ nhạy nào được ghi nhận.",
        "table": "| Thử nghiệm | Họ phương pháp | Loại | Số seed/fold | Chỉ số | Trung bình | Độ lệch chuẩn | Δ so với baseline | Trạng thái |",
        "baseline_row": "Baseline đã đăng ký",
        "dataset": "Tập dữ liệu {name} (phiên bản {version}): {train} dòng huấn luyện, {val} dòng kiểm định, {feat} đặc trưng (chỉ siêu dữ liệu phát triển đã đăng ký).",
        "protocol": "Giao thức đánh giá: mô hình chỉ được huấn luyện trên tập train và chấm điểm trên tập validation phát triển; chỉ số {metric}; số seed/fold mỗi thử nghiệm: {seeds}.",
        "models": "Mô hình: {models}. Baseline: {baseline}.",
        "seeds_label": "số seed/fold mỗi thử nghiệm",
        "removed": "{n} câu văn không qua kiểm định và đã bị loại bỏ (xem report.validation).",
        "ablation_table": "| Thử nghiệm ablation | Thử nghiệm đối chứng | Yếu tố thay đổi | Trung bình | Độ lệch chuẩn | Trung bình đối chứng | Δ so với đối chứng | Δ so với baseline | Trạng thái |",
        "stats_table": "| So sánh (A − B) | Đơn vị | n | Chênh lệch TB | KTC 95% | Kiểm định | p | p đảo dấu |",
        "no_stats": "Không thực hiện kiểm định thống kê: không có điểm theo fold hoặc theo seed được ghép cặp.",
        "stats_caveat": "So sánh ghép cặp chỉ dùng các fold CV trên tập huấn luyện phát triển hoặc các seed chung; kiểm định theo fold coi các fold là độc lập nên lạc quan.",
        "deterministic": "Các thử nghiệm {ids} tất định theo seed (điểm giống nhau ở mọi seed); lặp seed không đo được độ biến thiên.",
        "confounded": "Ablation {id} khác thử nghiệm đối chứng {c} ở nhiều hơn yếu tố đã khai báo ({what}); Δ so với đối chứng không quy được cho riêng yếu tố đó.",
        "control_other_dataset": "{c} (tập dữ liệu khác; không tính Δ)",
        "facts_head": "Dữ kiện rút từ mã (mã nguồn đã chạy của vòng được chọn của mỗi thử nghiệm):",
        "search_yes": "tìm kiếm siêu tham số {methods} trên {grid}",
        "search_no": "không tìm kiếm siêu tham số",
        "cv_code_yes": "có kiểm định chéo bên trong mã",
        "cv_code_no": "không có kiểm định chéo trong mã thử nghiệm",
        "cv_eval": "CV phân tầng {k} fold trên tập huấn luyện (trung bình {mean})",
        "cv_none": "không có đánh giá CV k-fold",
        "preproc": "tiền xử lý: {steps}",
        "params": "tham số ước lượng đặt trong mã: {params}",
        "seed_beh": "hành vi theo seed: {b}",
        "control": "thử nghiệm đối chứng: {c}",
        "origin_requirement": "thiết kế do chương trình lập từ mẫu mặc định cho yêu cầu còn thiếu của nhiệm vụ "
        "({item}), không do cố vấn đề xuất",
        "abstract_label": "Trích tóm tắt",
        "no_abstract": "(không lưu tóm tắt)",
        "no_target_dataset_paper": "Không bài báo nào được đánh giá báo cáo kết quả trên tập dữ liệu mục tiêu: {n} "
        "bài báo hỗ trợ nghiên cứu cùng phương pháp hoặc tính chất trên các tập dữ liệu khác hoặc về mặt lý thuyết "
        "(phạm vi bằng chứng: tập dữ liệu khác), nên chúng chỉ cung cấp thông tin cho câu hỏi loại {qtype}, không "
        "báo cáo kết quả trên tập dữ liệu được nghiên cứu ở đây.",
        "scope_other": "tập dữ liệu khác",
        "scope_target": "tập dữ liệu mục tiêu",
        "premise_head": "Đánh giá tiền đề",
        "premise_status_questionable": "đáng nghi vấn",
        "premise_status_ill_posed": "đặt sai vấn đề",
        "premise_intro": 'Mục tiêu ban đầu ("{objective}") được đánh giá là {status} trước mọi thử nghiệm: {why}',
        "premise_implication": "hệ quả",
        "premise_results": "Các kết quả lý thuyết đã biết do bước kiểm tra tiền đề nêu:",
        "premise_found": "Các bài báo truy xuất được có tóm tắt nêu kết quả như vậy:",
        "premise_not_found": "Không bài báo truy xuất nào được xác nhận là nêu các kết quả này (truy vấn tiền đề: {queries}); đây là kiến thức nền của advisor, chưa được tài liệu truy xuất kiểm chứng.",
        "premise_reframe": "Câu hỏi được nghiên cứu thay thế: {reframe} Liên hệ với kết quả đã nêu: {link}",
        "premise_flags": "Các khẳng định trích từ tài liệu bị gắn cờ mâu thuẫn với kết quả đã nêu (giữ lại, không xoá):",
        "premise_result": "kết quả",
        "premise_limit": "Tiền đề: mục tiêu ban đầu được đánh giá là {status}; nghiên cứu xử lý một câu hỏi đã đặt lại. Tài liệu hỗ trợ cho kết quả đã nêu: {support}. Số khẳng định bị gắn cờ mâu thuẫn: {flags}.",
        "premise_unverified": "không truy xuất được (kiến thức nền của advisor, chưa kiểm chứng)",
        "premise_degraded_limit": "Tiền đề: bước kiểm tra tiền đề không trả về đánh giá hợp lệ nên tiền đề được ghi là đáng nghi vấn mà không nêu kết quả nào; mục tiêu được nghiên cứu như ban đầu.",
        "no_within_stats": "Không có kiểm định cặp trong từng tập dữ liệu (không có điểm theo fold hoặc theo seed); kiểm định liên tập dữ liệu được báo cáo riêng.",
    },
}

COMPARATIVE_RE = re.compile(
    r"\b(better|worse|outperform\w*|underperform\w*|higher|lower|improv\w*|exceed\w*|superior|inferior|beat\w*|"
    r"than|compared|versus|vs\.?|gain\w*|drop\w*|increase\w*|decrease\w*|surpass\w*|best|worst|degrad\w*|"
    r"highest|lowest|strongest|weakest|top-performing|leading)\b"
    r"|tốt hơn|kém hơn|cao hơn|thấp hơn|vượt|cải thiện|so với|giảm|tăng|tốt nhất",
    re.IGNORECASE,
)
CITATION_RE = re.compile(r"\[([^\[\]]+)\]")
NUMBER_RE = re.compile(r"(?<![\w.,])[-+−]?\d+(?:[.,]\d+)*%?")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹ\[(\d])")


# ---------------------------------------------------------------- evidence pack


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _assessed_ids(lo):
    """Direct/supporting ids the judge assessed for a cycle, whatever path the cycle took.

    Exploratory cycles copy the ids onto the outcome; blocked or not-eligible cycles keep them only in
    exploratory_eligibility or the screening diagnostics (including the last assessed pass).
    """
    diag = lo.get("diagnostics") or {}
    sources = [lo, lo.get("exploratory_eligibility") or {}, screening_evidence(diag)]
    if diag.get("last_assessed_screening"):
        sources.append(screening_evidence(diag["last_assessed_screening"]))
    out = {}
    for key in ("direct_paper_ids", "supporting_paper_ids"):
        out[key] = next((list(src[key]) for src in sources if src.get(key)), [])
    return out


def _literature(program):
    items, seen = [], {}
    for cycle in program["state"].get("cycles", []):
        lo = cycle.get("literature_outcome") or {}
        diag = lo.get("diagnostics") or {}
        last = diag.get("last_assessed_screening") or {}
        titles, abstracts, meta, scopes = {}, {}, {}, {}
        for d in (last, diag):
            titles.update(
                {c.get("paper_id"): c.get("title") for c in d.get("ranked_candidates", []) if isinstance(c, dict)}
            )
            meta.update({c.get("paper_id"): c for c in d.get("ranked_candidates", []) if isinstance(c, dict)})
            abstracts.update(
                {
                    x.get("paper_id"): x.get("abstract_excerpt")
                    for x in d.get("judge_decisions", [])
                    if isinstance(x, dict)
                }
            )
            scopes.update(
                {
                    x.get("paper_id"): x.get("evidence_scope")
                    for x in d.get("judge_decisions", [])
                    if isinstance(x, dict) and x.get("evidence_scope")
                }
            )
        qtype = (
            diag.get("question_type")
            or last.get("question_type")
            or (cycle.get("literature_context") or {}).get("question_type")
        )
        ids = _assessed_ids(lo)
        for role, key in (("direct", "direct_paper_ids"), ("supporting", "supporting_paper_ids")):
            for pid in ids[key]:
                if pid in seen:
                    continue
                seen[pid] = True
                items.append(
                    {
                        "id": pid,
                        "role": role,
                        "title": titles.get(pid) or "(title not recorded)",
                        "authors": list((meta.get(pid) or {}).get("authors") or []),
                        "year": (meta.get(pid) or {}).get("year"),
                        # The paper's own abstract (bounded), never the screening judge's note.
                        "abstract_excerpt": " ".join((abstracts.get(pid) or "").split())[:1200],
                        "evidence_scope": scopes.get(pid) or ("target_dataset" if role == "direct" else None),
                        "question_type": qtype,
                    }
                )
    return items


def literature_scope(literature):
    """Where the assessed (direct/supporting) literature's evidence comes from.

    ``no_target_dataset_paper`` is true only when every assessed paper has a recorded scope and none
    reported results on the target dataset; legacy items without a scope never trigger the statement.
    """
    assessed = [p for p in literature or [] if p.get("role") in {"direct", "supporting"}]
    target = [p["id"] for p in assessed if p.get("evidence_scope") == "target_dataset"]
    other = [p["id"] for p in assessed if p.get("evidence_scope") == "other_dataset"]
    qtypes = list(dict.fromkeys(p["question_type"] for p in assessed if p.get("question_type")))
    return {
        "question_types": qtypes,
        "target_dataset_paper_ids": target,
        "other_dataset_paper_ids": other,
        "no_target_dataset_paper": bool(assessed) and not target and len(other) == len(assessed),
    }


def no_target_dataset_statement(pack):
    scope = pack.get("literature_scope") or {}
    if not scope.get("no_target_dataset_paper"):
        return None
    qtype = "/".join(scope.get("question_types") or []) or "mechanism"
    return TEXT[pack["language"]]["no_target_dataset_paper"].format(
        n=len(scope["other_dataset_paper_ids"]), qtype=qtype
    )


def _best_round(trial):
    result = trial.get("result", {})
    return (
        next(
            (r for r in result.get("rounds", []) if r.get("round") == result.get("best_round")),
            {},
        )
        or {}
    )


def _cv_summary(result):
    cv = result.get("cv_evaluation") or {}
    if cv.get("status") != "completed":
        return {"status": cv.get("status") or "not_run", "folds": cv.get("folds")}
    per_fold = [v for v in cv.get("per_fold") or [] if _finite(v)]
    base = [v for v in cv.get("baseline_per_fold") or [] if _finite(v)]
    return {
        "status": "completed",
        "split": cv.get("split"),
        "folds": len(per_fold),
        "per_fold": per_fold,
        "mean": sum(per_fold) / len(per_fold) if per_fold else None,
        "baseline_per_fold": base,
        "baseline_mean": sum(base) / len(base) if base else None,
        "fold_fingerprint": cv.get("fold_fingerprint"),
        "train_fingerprint": cv.get("train_fingerprint"),
    }


def _trial_row(trial, baseline_score):
    result = trial.get("result", {})
    best = _best_round(trial)
    metrics = best.get("metrics") or {}
    mean = metrics.get("mean") if _finite(metrics.get("mean")) else None
    std = metrics.get("seed_stddev") if _finite(metrics.get("seed_stddev")) else None
    spec = trial.get("spec", {})
    per_seed = [v for v in metrics.get("per_seed", []) if _finite(v)]
    code_facts = best.get("code_facts") or (facts.code_facts(best["code"]) if best.get("code") else {"parsed": False})
    observed = best.get("observed_design") or result.get("observed_design") or {}
    return {
        "id": trial.get("job_id"),
        "dataset_id": trial.get("dataset_id"),
        "method_family": rigor.method_family(trial) or "unknown",
        "trial_kind": trial.get("trial_kind") or "main",
        "hypothesis": (spec.get("hypothesis") or "")[:500],
        "method_description": (spec.get("method_description") or "")[:500],
        "manipulated_factor": (trial.get("ablation") or {}).get("manipulated_factor") or spec.get("manipulated_factor"),
        "control_reference": (trial.get("ablation") or {}).get("control_reference") or spec.get("control_reference"),
        "metric": spec.get("metric") or result.get("selection_metric") or "accuracy",
        "seeds": len(spec.get("seeds") or []),
        "seed_values": list(spec.get("seeds") or []),
        "cv_folds": _cv_summary(result).get("folds") if _cv_summary(result)["status"] == "completed" else None,
        "mean": mean,
        "std": std,
        "per_seed": per_seed,
        "seed_behaviour": facts.seed_determinism(per_seed),
        "cv": _cv_summary(result),
        # Facts derived from the executed source of the selected (final valid) round.
        "code_facts": code_facts,
        "observed_pipeline": observed.get("summary"),
        "observed_hyperparameters": observed.get("hyperparameters") or {},
        "delta_vs_baseline": (mean - baseline_score) if mean is not None and baseline_score is not None else None,
        "quality_status": result.get("quality_status"),
        "valid": rigor.is_valid(trial),
        "executed_design": result.get("executed_mechanism_summary"),
        "requirement_item": (trial.get("requirement") or {}).get("key"),
    }


def _resolve_controls(trials):
    """Ablation control: the earlier trial whose id appears in control_reference (None = registered baseline)."""
    by_id = {t["id"]: t for t in trials if t.get("id")}
    for t in trials:
        ref = str(t.get("control_reference") or "")
        control = next((tid for tid in by_id if tid != t["id"] and tid in ref), None)
        t["ablation_control_id"] = control if t["trial_kind"] == "ablation" or control else None
        c = by_id.get(control) if control else None
        # Scores on different datasets are not comparable: no Δ vs a control on another dataset.
        same_dataset = bool(c) and c.get("dataset_id") == t.get("dataset_id")
        t["control_dataset_mismatch"] = bool(c) and not same_dataset
        t["control_mean"] = c["mean"] if same_dataset else None
        t["delta_vs_control"] = (
            t["mean"] - c["mean"] if same_dataset and t["mean"] is not None and c["mean"] is not None else None
        )
        t["ablation_confounds"] = _confounds(t, c) if c and t["trial_kind"] == "ablation" else []


def _confounds(trial, control):
    """Code-observed differences besides the declared factor (search, CV, preprocessing, model family)."""
    a, b = trial.get("code_facts") or {}, control.get("code_facts") or {}
    out = []
    if trial.get("dataset_id") != control.get("dataset_id"):
        out.append(f"dataset: control={control.get('dataset_id')}, ablation={trial.get('dataset_id')}")
    if not (a.get("parsed") and b.get("parsed")):
        return out
    if a.get("hyperparameter_search") != b.get("hyperparameter_search"):
        out.append(
            f"hyperparameter search: control={'yes' if b.get('hyperparameter_search') else 'no'}, "
            f"ablation={'yes' if a.get('hyperparameter_search') else 'no'}"
        )
    if a.get("preprocessing_steps") != b.get("preprocessing_steps"):
        out.append(f"preprocessing: control={b.get('preprocessing_steps')}, ablation={a.get('preprocessing_steps')}")
    if trial.get("method_family") != control.get("method_family"):
        out.append(f"model family: control={control.get('method_family')}, ablation={trial.get('method_family')}")
    return out


def _statistics(trials):
    """Paired comparisons on development scores; never on validation-of-record holdouts or test data."""
    comparisons = []
    valid = [t for t in trials if t["valid"] and t["mean"] is not None]
    for t in valid:
        cv = t["cv"]
        if cv["status"] == "completed" and len(cv["baseline_per_fold"]) == len(cv["per_fold"]):
            c = stats.paired_comparison(
                cv["per_fold"], cv["baseline_per_fold"], unit="cv_fold", a_id=t["id"], b_id="baseline"
            )
            if c:
                comparisons.append(c)
    for i, a in enumerate(valid):
        for b in valid[i + 1 :]:
            if a.get("dataset_id") != b.get("dataset_id"):
                continue
            ca, cb = a["cv"], b["cv"]
            c = None
            if (
                ca["status"] == cb["status"] == "completed"
                and ca["fold_fingerprint"]
                and ca["fold_fingerprint"] == cb["fold_fingerprint"]
                and ca["train_fingerprint"] == cb["train_fingerprint"]
            ):
                c = stats.paired_comparison(ca["per_fold"], cb["per_fold"], unit="cv_fold", a_id=a["id"], b_id=b["id"])
            elif (
                a["seed_values"]
                and a["seed_values"] == b["seed_values"]
                and len(a["per_seed"]) == len(b["per_seed"]) == len(a["seed_values"])
                # Seeds measure variability only when both estimators are seed-sensitive.
                and a["seed_behaviour"] == b["seed_behaviour"] == "seed_sensitive"
            ):
                c = stats.paired_comparison(a["per_seed"], b["per_seed"], unit="seed", a_id=a["id"], b_id=b["id"])
            if c:
                comparisons.append(c)
    return {
        "comparisons": comparisons,
        "performed": bool(comparisons),
        "note": (
            "Paired comparisons over stratified k-fold CV folds of the development training split (and over shared "
            "seeds for seed-sensitive estimators). No test or holdout data were used."
            if comparisons
            else "No paired per-fold or per-seed scores were available; no statistical test was performed."
        ),
    }


def build_evidence_pack(program, report, catalog):
    state, mission = program["state"], program["mission"]
    baseline = state.get("baseline_result") or {}
    baseline_score = None
    metric = next((t.get("spec", {}).get("metric") for t in campaign.trials(program)), None) or "accuracy"
    vm = baseline.get("validation_metrics") or {}
    for v in (vm.get(metric), baseline.get("validation_score"), baseline.get("score")):
        if _finite(v):
            baseline_score = v
            break
    if baseline_score is None:
        for t in campaign.trials(program):
            v = t.get("result", {}).get("baseline_validation")
            if _finite(v):
                baseline_score = v
                break
    # Multi-dataset missions: baselines, best scores and comparisons are per dataset.
    multi = bool(state.get("per_dataset_incumbents"))
    baselines = state.get("baseline_results", {}) if multi else {}
    trials = [
        _trial_row(
            t,
            (
                baselines.get(t.get("dataset_id"), {}).get("validation_metrics", {}).get(metric)
                if multi
                else baseline_score
            ),
        )
        for t in campaign.trials(program)
        if t.get("job_id")
    ]
    for t in trials:
        local = [
            r["mean"]
            for r in trials
            if r["valid"] and r["mean"] is not None and (not multi or r.get("dataset_id") == t.get("dataset_id"))
        ]
        local_best = max(local) if local else None
        t["delta_vs_best"] = (t["mean"] - local_best) if t["mean"] is not None and local_best is not None else None
    abl_ids = (
        next(
            (
                i.get("detail")
                for i in (report.get("rigor") or {}).get("items", [])
                if i.get("item") == "ablation_trials"
            ),
            None,
        )
        or []
    )
    for t in trials:
        if t["id"] in abl_ids:
            t["trial_kind"] = "ablation"
    # After ablation relabelling, so ablations never stand in for a family's main design.
    cross_dataset = stats.cross_dataset_comparisons(trials)
    _resolve_controls(trials)
    used = {t.get("dataset_id") for t in campaign.trials(program)} | {mission.get("baseline_dataset_id")}
    used.update(mission.get("baseline_dataset_ids", []))
    datasets = [
        {k: d.get(k) for k in ("dataset_id", "name", "version", "train_rows", "validation_rows", "features")}
        for d in catalog
        if d.get("dataset_id") in used
    ]
    exploratory = report.get("exploratory_study") or {}
    literature = _literature(program)
    premise_pack = _premise_pack(
        report.get("premise_assessment") or premise.summary(state, objective=mission.get("objective"))
    )
    known = {p["id"] for p in literature}
    for p in (premise_pack or {}).get("retrieved_papers", []):
        if p["id"] not in known:
            literature.append(
                {
                    "id": p["id"],
                    "role": "premise",
                    "title": p["title"],
                    "authors": p.get("authors") or [],
                    "year": p.get("year"),
                    "abstract_excerpt": _premise_excerpt(p),
                }
            )
    if premise_pack:
        # Advisor prose may only name papers of this pack (idempotent on an already sanitized summary).
        clean, hits = prose_attribution.sanitize_premise(
            premise_pack, literature, allowed_texts=[mission.get("objective")]
        )
        premise_pack = {**clean, "unverified_attributions": [*premise_pack.get("unverified_attributions", []), *hits]}
    return {
        "language": mission.get("report_language", "en"),
        "objective": mission.get("objective"),
        "scope": mission.get("scope"),
        "terminal_status": report.get("terminal_status"),
        "blocked_reason": report.get("blocked_reason"),
        "stop_reason": report.get("stop_reason"),
        "is_exploratory": bool(report.get("is_exploratory")),
        "exploratory_label": exploratory.get("label"),
        "exploratory_statement": exploratory.get("statement"),
        "literature": literature,
        "literature_scope": literature_scope(literature),
        "premise": premise_pack,
        "datasets": datasets,
        "baseline": {"name": mission.get("baseline"), "metric": metric, "score": baseline_score},
        "trials": trials,
        "statistics": _statistics(trials),
        "multi_dataset": multi,
        "cross_dataset": cross_dataset,
        "dataset_properties": state.get("dataset_properties", {}),
        "baselines": baselines,
        "rigor": {k: v for k, v in (report.get("rigor") or {}).items() if k != "families"},
        "final_test": "not_performed",
        "usage": state.get("usage", {}),
    }


def _premise_excerpt(paper):
    """Bounded abstract of a premise paper plus its validated quote (the quote may lie beyond the bound)."""
    excerpt, quote = paper.get("abstract_excerpt") or "", paper.get("evidence_quote") or ""
    return excerpt if quote and quote in excerpt else " ".join(x for x in (excerpt, quote) if x)


def _premise_pack(summary):
    if not summary:
        return None
    return {
        "premise_status": summary.get("premise_status"),
        "assessment_degraded": bool(summary.get("assessment_degraded")),
        "unverified_attributions": list(summary.get("unverified_attributions") or []),
        "explanation": summary.get("explanation"),
        "known_theoretical_results": [
            {**r, "number": i} for i, r in enumerate(summary.get("known_theoretical_results") or [], 1)
        ],
        "suggested_reframe": summary.get("suggested_reframe"),
        "reframe_link": summary.get("reframe_link"),
        "premise_queries": summary.get("premise_queries") or [],
        "premise_search_status": summary.get("premise_search_status"),
        "retrieved_papers": [
            {
                "id": p.get("paper_id"),
                "title": p.get("title") or "(title not recorded)",
                "doi": p.get("doi"),
                "year": p.get("year"),
                "authors": list(p.get("authors") or []),
                "evidence_quote": p.get("evidence_quote"),
                "abstract_excerpt": p.get("abstract_excerpt") or "",
            }
            for p in summary.get("retrieved_papers") or []
            if p.get("paper_id")
        ],
        "flagged_claims": [
            {k: f.get(k) for k in ("claim_id", "claim_text", "result_number", "incompatible_concepts")}
            for f in summary.get("flagged_claims") or []
        ],
    }


def premise_lines(pack):
    """Deterministic Premise assessment block (Introduction); only retrieved papers are cited."""
    pr = pack.get("premise") or {}
    if not pr or pr.get("premise_status") in (None, "sound"):
        return []
    t = TEXT[pack["language"]]
    status = t["premise_status_" + pr["premise_status"]]
    lines = [
        f"### {t['premise_head']}",
        t["premise_intro"].format(objective=pack.get("objective"), status=status, why=pr.get("explanation") or ""),
    ]
    results = [
        f"{i}. {r.get('statement')} — {t['premise_implication']}: {r.get('implication_for_question')}"
        for i, r in enumerate(pr.get("known_theoretical_results") or [], 1)
    ]
    if results:
        lines.append(t["premise_results"] + "\n" + "\n".join(results))
    papers = pr.get("retrieved_papers") or []
    if papers:
        lines.append(
            t["premise_found"]
            + "\n"
            + "\n".join(
                f"- [{p['id']}] {p['title']}"
                + (f" (doi:{p['doi']})" if p.get("doi") else "")
                + (f': "{_short(p["evidence_quote"], 300)}"' if p.get("evidence_quote") else "")
                for p in papers
            )
        )
    else:
        lines.append(t["premise_not_found"].format(queries="; ".join(pr.get("premise_queries") or []) or "—"))
    if pr.get("assessment_degraded"):
        return lines[:2]
    lines.append(t["premise_reframe"].format(reframe=pr.get("suggested_reframe"), link=pr.get("reframe_link")))
    if pr.get("flagged_claims"):
        lines.append(
            t["premise_flags"]
            + "\n"
            + "\n".join(
                f'- {f["claim_id"]}: "{_short(f["claim_text"], 300)}" ({t["premise_result"]} {f["result_number"]})'
                for f in pr["flagged_claims"]
            )
        )
    return lines


def premise_limitation(pack):
    pr = pack.get("premise") or {}
    if not pr or pr.get("premise_status") in (None, "sound"):
        return None
    t = TEXT[pack["language"]]
    if pr.get("assessment_degraded"):
        return t["premise_degraded_limit"]
    found = pr.get("retrieved_papers") or []
    return t["premise_limit"].format(
        status=t["premise_status_" + pr["premise_status"]],
        support=(" ".join(f"[{p['id']}]" for p in found) if found else t["premise_unverified"]),
        flags=len(pr.get("flagged_claims") or []),
    )


# ---------------------------------------------------------------- validator


def _pack_numbers(obj, out):
    if isinstance(obj, dict):
        for v in obj.values():
            _pack_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _pack_numbers(v, out)
    elif _finite(obj):
        out.add(float(obj))
    return out


def _text_numbers(pack, out):
    # Numbers literally stated in method descriptions / dataset identity (e.g. hyperparameters),
    # never in hypotheses or expectations, so prose cannot restate an expected result as observed.
    texts = [r.get("method_description") or "" for r in pack["trials"]]
    texts += [r.get("manipulated_factor") or "" for r in pack["trials"]]
    texts += [f"{d.get('name')} {d.get('version')}" for d in pack["datasets"]]
    for text in texts:
        for m in NUMBER_RE.finditer(text):
            out.update(_parse_number(m.group(0)))
    return out


def _parse_number(token):
    tok = token.replace("−", "-").rstrip("%")
    candidates = set()
    for variant in (tok.replace(",", ""), tok.replace(".", "").replace(",", "."), tok.replace(",", ".")):
        try:
            candidates.add(float(variant))
        except ValueError:
            pass
    return candidates


def _decimals(token):
    tok = token.rstrip("%")
    m = re.search(r"[.,](\d+)$", tok)
    return len(m.group(1)) if m else 0


def number_supported(token, values):
    percent = token.endswith("%")
    decimals = _decimals(token)
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    for claimed in _parse_number(token):
        for v in values:
            scaled = [v * 100] if percent else [v, v * 100]
            if any(abs(abs(claimed) - abs(s)) <= tol for s in scaled):
                return True
    return False


def split_sentences(text):
    out = []
    for para in re.split(r"\n\s*\n", text or ""):
        para = " ".join(para.split())
        if para:
            out.extend(s.strip() for s in SENTENCE_RE.split(para) if s.strip())
    return out


STATISTICAL_RE = re.compile(
    r"\b(significan\w*|statistical\w*|confirm(s|ed|ing)?|prov(e|es|ed|en|ing)|demonstrat\w*\s+that|conclusive\w*|"
    r"p\s*[<=>]|p-value\w*)\b|có ý nghĩa thống kê|khẳng định|chứng minh",
    re.IGNORECASE,
)
SIGNIFICANCE_RE = re.compile(r"\bsignifican\w*|có ý nghĩa thống kê", re.IGNORECASE)
TUNING_RE = re.compile(
    r"\b(tun(e|ed|ing)|hyper-?parameters?\s+(were\s+|was\s+)?(search\w*|select\w*|optimi[sz]\w*|tun\w*|determin\w*|"
    r"chosen|choose)|grid[- ]search\w*|random(ized)?[- ]search\w*|\w*SearchCV|cross[- ]?validat\w*|k-fold|\d+-fold|"
    r"nested\s+cv)\b|tinh chỉnh|kiểm định chéo",
    re.IGNORECASE,
)
CV_ONLY_RE = re.compile(r"\b(cross[- ]?validat\w*|k-fold|\d+-fold)\b|kiểm định chéo", re.IGNORECASE)
SEARCH_RE = re.compile(
    r"\b(tun(e|ed|ing)|hyper-?parameters?\s+(were\s+|was\s+)?(search\w*|select\w*|optimi[sz]\w*|tun\w*|determin\w*|"
    r"chosen|choose)|grid[- ]search\w*|random(ized)?[- ]search\w*|\w*SearchCV)\b|tinh chỉnh",
    re.IGNORECASE,
)
CONTROLLED_RE = re.compile(
    r"\b(constant|held fixed|kept fixed|fixed all|unchanged|identical (settings|configuration)|single[- ]factor|"
    r"only (difference|change)|isolat\w+|controlled (comparison|ablation))\b|giữ nguyên|cố định",
    re.IGNORECASE,
)
NEGATION_RE = re.compile(r"\b(no|not|without|never|none|default)\b|không", re.IGNORECASE)
SEED_RE = re.compile(r"\bseeds?\b|hạt giống|\bseed\b", re.IGNORECASE)
ROBUST_RE = re.compile(
    r"\b(robust\w*|stab(le|ility)|reliab\w*|consisten\w*|variab\w*|insensitiv\w*|reproducib\w*)\b|ổn định|bền vững",
    re.IGNORECASE,
)
METHOD_HEADS = (
    "classifier",
    "classifiers",
    "model",
    "models",
    "network",
    "networks",
    "method",
    "methods",
    "approach",
    "approaches",
    "algorithm",
    "algorithms",
    "fusion",
    "template",
    "templates",
    "ensemble",
    "ensembles",
    "kernel",
    "kernels",
    "regression",
    "tree",
    "trees",
    "forest",
    "forests",
    "machine",
    "machines",
    "system",
    "systems",
    "technique",
    "techniques",
    "combination",
    "combiner",
    "combiners",
    "learning",
    "selection",
)
GENERIC_MODIFIERS = frozenset(
    "a an the this that these those their its our his her multiple several various different other new novel "
    "proposed existing such specific single many some both each all individual same related previous prior "
    "classification classifier classifiers method methods model models based using use uses used and or of for "
    "with on in to by as from study studies work works paper papers research another one two".split()
    # Verbs and adverbs that commonly precede a method noun phrase.
    + "explore explores explored focus focuses focused combine combines combined combining use uses used apply applies "
    "applied propose proposes evaluate evaluates evaluated compare compares compared investigate investigates "
    "investigated address addresses addressed develop develops developed present presents presented introduce "
    "introduces introduced train trains trained improve improves improved achieve achieves achieved show shows "
    "showed employ employs employed adopt adopts adopted examine examines examined test tests tested primarily "
    "mainly also then which whose where when than into over between their via".split()
)
# Function words, reporting verbs and generic adjectives that precede method nouns but never name a method.
NON_METHOD_WORDS = (
    GENERIC_MODIFIERS
    | prose_attribution.NON_TERMS
    | frozenset(
        "like unlike identify identifies characterize characterise characterizes characterises determine determines "
        "select selects detect detects enable enables allow allows yield yields obtain obtains assess assesses "
        "traditional conventional standard classical classic popular common modern simple typical alternative "
        "several numerous certain respective corresponding suitable appropriate effective efficient powerful".split()
    )
)
ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,}[a-z]?\b")


def _norm_words(text):
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", (text or "").lower())}


def method_terms(sentence):
    """Method-like words in a sentence: modifiers of method head nouns, and acronyms."""
    body = CITATION_RE.sub(" ", sentence)
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9-]*", body)
    terms = set()
    heads = set(METHOD_HEADS)
    for i, tok in enumerate(tokens):
        if tok.lower() in heads:
            # Only the contiguous modifier chain right before the head noun names a method:
            # "methods like neural networks" -> "neural"; "to identify admissible methods" -> "admissible".
            for prev in reversed(tokens[max(0, i - 2) : i]):
                low = prev.lower()
                # Inflected words ("-ed", "-ing", "-es") are usually verbs, not method names.
                verbish = "-" not in prev and low.endswith(("ed", "ing", "es"))
                if low in NON_METHOD_WORDS or low in heads or len(prev) <= 2 or verbish:
                    break
                terms.add(prev)
    terms.update(m.group(0) for m in ACRONYM_RE.finditer(body))
    return terms


def _term_in(term, words, raw):
    parts = [p.rstrip("s") for p in re.findall(r"[a-z0-9]+", term.lower())]
    return bool(parts) and (all(p in words for p in parts) or term.lower() in raw)


def _cited_ids(sentence, citable_ids, literature_ids):
    cited = [c.strip() for group in CITATION_RE.findall(sentence) for c in re.split(r"[;,]", group) if c.strip()]
    # Bare literature ids written without brackets still count as citations.
    body = CITATION_RE.sub(" ", sentence)
    cited += [pid for pid in literature_ids if re.search(rf"(?<![\w]){re.escape(pid)}(?![\w])", body)]
    return list(dict.fromkeys(cited))


def _ctx_for(pack, values=None):
    trials = {t["id"]: t for t in pack["trials"] if t.get("id")}
    lit = {p["id"]: p for p in pack["literature"]}
    comparisons = (pack.get("statistics") or {}).get("comparisons") or []
    return {
        "values": values if values is not None else _text_numbers(pack, _pack_numbers(pack, set())),
        "trials": trials,
        "literature": lit,
        "citable": set(trials)
        | set(lit)
        | {d["dataset_id"] for d in pack["datasets"]}
        | {c["id"] for c in pack.get("cross_dataset", [])},
        "cross_dataset_ids": {c["id"] for c in pack.get("cross_dataset", [])},
        "multi_dataset": bool(pack.get("multi_dataset")),
        "dataset_ids": {d["dataset_id"] for d in pack["datasets"]},
        "dataset_names": {d["dataset_id"]: [d["dataset_id"], d.get("name") or ""] for d in pack["datasets"]},
        "cross_dataset": pack.get("cross_dataset", []),
        "comparisons": comparisons,
    }


# Statements about datasets in general (plural) must cite a cross-dataset test or state that none was run.
CROSS_DATASET_CLAIM_SECTIONS = frozenset({"abstract", "results", "ablation", "limitations", "conclusion"})
# A sentence about a cross-dataset comparison (not a within-dataset paired test).
CROSS_DATASET_TOPIC_RE = re.compile(
    r"\bcross[- ]dataset\b|\bacross\b[^.]*\bdatasets\b|\bdatasets\b|liên tập dữ liệu|các tập dữ liệu", re.I
)
CROSS_DATASET_RE = re.compile(r"\bdatasets\b|\bcác tập dữ liệu\b|\bđa tập dữ liệu\b", re.I)
# Generalisations over the evaluated data that do not use the word "datasets" (multi-dataset packs only).
GENERALISATION_RE = re.compile(
    r"\bdata(?:set)?[- ](?:dependent|specific|independent|agnostic)\b|\bdepends?\s+on\s+the\s+data(?:set)?\b"
    r"|\bin\s+general\b|\bgenerally\b|\bconsistently\b|\buniversally\b|\bwithout\s+exception\b"
    r"|\bacross\s+(?:all|every|the\s+board)\b|\bon\s+(?:every|all)\b|\bin\s+(?:every|all)\s+cases\b"
    r"|phụ thuộc vào (?:tập )?dữ liệu|nhìn chung|nhất quán|trên (?:mọi|tất cả)",
    re.I,
)
# Within-dataset units: a generalisation over seeds, folds or runs is not a claim across datasets.
WITHIN_DATASET_UNIT_RE = re.compile(r"\b(?:seeds?|folds?|runs?|splits?|repetitions?|repeats?)\b|hạt giống|fold", re.I)


def _generalises_across_data(body, cited, ctx):
    """A generalisation (no 'datasets' word) about the evaluated data: not scoped to seeds/folds, and not
    scoped to one dataset by its citations or by naming exactly one dataset."""
    if not GENERALISATION_RE.search(body) or WITHIN_DATASET_UNIT_RE.search(body):
        return False
    cited_datasets = {ctx["trials"][c].get("dataset_id") for c in cited if c in ctx.get("trials", {})}
    cited_datasets |= {c for c in cited if c in ctx.get("dataset_ids", set())}
    if len(cited_datasets) == 1:
        return False
    low = body.lower()
    named = {
        d
        for d, names in ctx.get("dataset_names", {}).items()
        if any(n and re.search(rf"(?<![\w-]){re.escape(n.lower())}(?![\w-])", low) for n in names)
    }
    return len(named) != 1


NO_CROSS_TEST_RE = re.compile(
    r"\bno\b[^.]*\b(?:statistical\s+)?test\b[^.]*\b(?:was|were)\s+(?:performed|run|conducted)\b"
    r"|\bnot\s+(?:statistically\s+)?tested\b|không[^.]*kiểm định",
    re.I,
)


def _claim_checks(sentence, body, section, cited, ctx):
    # "No (cross-dataset) test was performed" is false when the pack holds a cross-dataset test.
    if (
        ctx.get("multi_dataset")
        and ctx.get("cross_dataset")
        and NO_CROSS_TEST_RE.search(body)
        and CROSS_DATASET_TOPIC_RE.search(body)
    ):
        return "false_no_cross_dataset_test"
    if (
        section in CROSS_DATASET_CLAIM_SECTIONS
        and ctx.get("multi_dataset")
        and (CROSS_DATASET_RE.search(body) or _generalises_across_data(body, cited, ctx))
        and not (set(cited) & ctx.get("cross_dataset_ids", set()))
        and not NO_CROSS_TEST_RE.search(body)
    ):
        return "cross_dataset_claim_requires_test"
    trials, lit = ctx["trials"], ctx["literature"]
    cited_trials = [trials[c] for c in cited if c in trials]
    targets = cited_trials or list(trials.values())
    # (b) statistical language needs a test in the pack that involves a cited trial.
    if STATISTICAL_RE.search(body):
        ids = {t["id"] for t in cited_trials}
        if len(ids) >= 2:  # a test between the cited trials themselves
            involved = [c for c in ctx["comparisons"] if c["a"] in ids and c["b"] in ids]
        else:  # one cited trial: an ablation against its control, otherwise against the registered baseline
            ref = (
                next((t.get("ablation_control_id") for t in cited_trials if t.get("trial_kind") == "ablation"), None)
                or "baseline"
            )
            involved = [c for c in ctx["comparisons"] if {c["a"], c["b"]} == ids | {ref}]
        if section == "limitations" and not cited_trials and ctx["comparisons"]:
            involved = ctx["comparisons"]  # caveats about the tests that were performed
        if set(cited) & ctx.get("cross_dataset_ids", set()):
            involved += [c for c in ctx.get("cross_dataset", []) if c["id"] in cited]
        if not involved:
            return "statistical_claim_without_test"
        if SIGNIFICANCE_RE.search(body) and not NEGATION_RE.search(body):
            if not any(c.get("p_value") is not None and c["p_value"] < 0.05 for c in involved):
                return "significance_claim_not_supported_by_test"
    # (a) tuning / cross-validation claims must match code-derived facts.
    if TUNING_RE.search(body) and targets:
        negated = bool(NEGATION_RE.search(body))
        if SEARCH_RE.search(body):
            has = [bool((t.get("code_facts") or {}).get("hyperparameter_search")) for t in targets]
        else:
            has = [
                bool((t.get("code_facts") or {}).get("cross_validation_in_code"))
                or (t.get("cv") or {}).get("status") == "completed"
                for t in targets
            ]
        if (not negated and not all(has)) or (negated and any(has)):
            return "tuning_claim_contradicts_code_facts"
    # Robustness / stability claims from seeds on a deterministic estimator measure nothing.
    if SEED_RE.search(body) and ROBUST_RE.search(body) and not NEGATION_RE.search(body):
        if any(t.get("seed_behaviour") == "deterministic_under_seeds" for t in targets):
            return "seed_robustness_claim_on_deterministic_trial"
    # An ablation that changed more than its declared factor cannot be described as controlled.
    if CONTROLLED_RE.search(body) and any(t.get("ablation_confounds") for t in cited_trials):
        return "controlled_claim_on_confounded_ablation"
    # (c) comparative claims need a trial citation (a paper citation suffices in related work).
    if section in COMPARATIVE_SECTIONS and COMPARATIVE_RE.search(body):
        ok = bool(cited_trials) or (section == "related_work" and any(c in lit for c in cited))
        if not ok:
            return "comparative_claim_without_trial_citation"
        # (d) an ablation is compared against its own control trial.
        for t in cited_trials:
            if t.get("trial_kind") == "ablation" and t.get("ablation_control_id"):
                if t["ablation_control_id"] not in cited:
                    return "ablation_comparison_without_control_citation"
    # Related work: method names attributed to papers must appear in their title/abstract excerpt.
    if section == "related_work":
        cited_papers = [lit[c] for c in cited if c in lit]
        terms = method_terms(sentence) - {c for c in cited}
        if terms and not cited_papers:
            return "literature_claim_without_paper_citation"
        for term in sorted(terms):
            hits = [
                p
                for p in cited_papers
                if _term_in(
                    term,
                    _norm_words(f"{p['title']} {p.get('abstract_excerpt', '')}"),
                    f"{p['title']} {p.get('abstract_excerpt', '')}".lower(),
                )
            ]
            if not hits:
                return f"method_not_in_cited_abstract:{term}"
            if len(cited_papers) > 1 and len(hits) < len(cited_papers):
                return f"method_attributed_to_papers_not_mentioning_it:{term}"
    return None


def validate_sentence(sentence, section, values, citable_ids=None, trial_ids=None, *, ctx=None):
    if ctx is None:  # legacy signature: numbers, citations, comparatives only
        ctx = {
            "values": values,
            "trials": {t: {"id": t} for t in trial_ids or ()},
            "literature": {},
            "citable": set(citable_ids or ()),
            "comparisons": [],
        }
    cited = _cited_ids(sentence, ctx["citable"], list(ctx["literature"]))
    bad_cites = [c for c in cited if c not in ctx["citable"]]
    if bad_cites:
        return f"unknown_citation:{','.join(bad_cites)}"
    body = CITATION_RE.sub(" ", sentence)
    for m in NUMBER_RE.finditer(body):
        if not number_supported(m.group(0), ctx["values"]):
            return f"unsupported_number:{m.group(0)}"
    if section == "title":
        return "statistical_claim_without_test" if STATISTICAL_RE.search(body) else None
    return _claim_checks(sentence, body, section, cited, ctx)


def _prepared(prose, pack, ctx):
    """Per section: (sentence, sanitized sentence, attribution hits, removed_reason or None).

    Shared by the citation-support collection pass and the validator, so both see the same sentences.
    """
    refs = pack.get("literature") or []
    allowed = [pack.get("objective"), (pack.get("premise") or {}).get("suggested_reframe")]
    for section in PROSE_SECTIONS:
        for s in split_sentences(prose.get(section, "")):
            # Author-year / title mentions not matching a pack paper become unattributed statements.
            clean, hits = prose_attribution.sanitize_attributions(s, refs, allowed)
            gone = "unverified_attribution" if hits and len(clean.split()) < 3 else None
            yield section, s, clean, hits, gone


def citation_items(prose, pack):
    """Every (sentence, cited paper) pair the citation-support check must judge."""
    ctx = _ctx_for(pack)
    items, seen = [], set()
    for _section, _s, clean, _hits, gone in _prepared(prose or {}, pack, ctx):
        if gone or _cited_unknown(clean, ctx):
            continue
        for pid in prose_attribution.cited_papers(clean, ctx["literature"]):
            key = citation_support.item_key(clean, pid)
            if key in seen:
                continue
            seen.add(key)
            paper = ctx["literature"][pid]
            items.append(
                {
                    "key": key,
                    "sentence": clean,
                    "paper_id": pid,
                    "title": paper.get("title"),
                    "abstract_excerpt": paper.get("abstract_excerpt"),
                }
            )
    return items


async def check_citations(prose, pack, invoke=None, *, job_id=None):
    """LLM support verdicts for every cited paper in the prose: {item key: raw verdict}."""
    items = citation_items(prose, pack)
    if not items:
        return {}
    return await citation_support.check_items(items, invoke, job_id=job_id)


def validate_prose(prose, pack, citation_verdicts=None):
    """Validate LLM prose against the pack. citation_verdicts: output of check_citations (missing -> unchecked)."""
    ctx = _ctx_for(pack)
    kept, removed, checked = {s: [] for s in PROSE_SECTIONS}, [], 0
    unverified, unsupported, citation_checks = [], [], []
    refs = pack.get("literature") or []
    allowed = [pack.get("objective"), (pack.get("premise") or {}).get("suggested_reframe")]
    verdicts = citation_verdicts or {}
    for section, original, s, hits, gone in _prepared(prose, pack, ctx):
        checked += 1
        for h in hits:
            unverified.append({"section": section, **h, "sentence": original, "rewritten": s})
        if gone:
            removed.append({"section": section, "sentence": original, "reason": gone})
            continue
        # Every cited paper must support the sentence; papers that do not are dropped from the citation.
        if not _cited_unknown(s, ctx):
            per_paper = {
                pid: verdicts.get(citation_support.item_key(s, pid))
                for pid in prose_attribution.cited_papers(s, ctx["literature"])
            }
            supported, records = prose_attribution.drop_unsupported_citations(s, ctx["literature"], per_paper)
            for r in records:
                citation_checks.append({"section": section, "sentence": s, **r})
                if r["decision"] == "dropped":
                    unsupported.append(
                        {
                            "section": section,
                            **r,
                            "sentence": s,
                            "action": "sentence_removed" if supported is None else "dropped_from_citation",
                            "rewritten": supported,
                        }
                    )
            if supported is None:
                removed.append({"section": section, "sentence": s, "reason": "unsupported_citation"})
                continue
            s = supported
        why = validate_sentence(s, section, ctx["values"], ctx=ctx)
        if why:
            removed.append({"section": section, "sentence": s, "reason": why})
        else:
            kept[section].append(s)
    kept = {k: " ".join(v) for k, v in kept.items()}
    title = " ".join((prose.get("title") or "").split())
    if title:
        clean, hits = prose_attribution.sanitize_attributions(title, refs, allowed)
        unverified += [{"section": "title", **h, "sentence": title, "rewritten": clean} for h in hits]
        title = clean
    if title and validate_sentence(title, "title", ctx["values"], ctx=ctx):
        removed.append({"section": "title", "sentence": title, "reason": "title_failed_validation"})
        title = ""
    reasons = {}
    for r in removed:
        key = r["reason"].split(":")[0]
        reasons[key] = reasons.get(key, 0) + 1
    stats_ = {}
    for c in citation_checks:
        stats_[c["verdict"]] = stats_.get(c["verdict"], 0) + 1
    return (
        kept,
        title,
        {
            "sentences_checked": checked,
            "sentences_removed": len(removed),
            "removed_by_reason": reasons,
            "removed": removed,
            "unverified_attribution": unverified,
            "unsupported_citation": unsupported,
            "citation_checks": citation_checks,
            "citation_check_stats": stats_,
            "citation_unchecked": stats_.get("unchecked", 0),
        },
    )


def _cited_unknown(sentence, ctx):
    return [c for c in _cited_ids(sentence, ctx["citable"], list(ctx["literature"])) if c not in ctx["citable"]]


# ---------------------------------------------------------------- deterministic content


def _fmt(v, digits=4):
    return "—" if v is None else f"{v:.{digits}f}"


def results_table(pack, *, kinds=None):
    dataset_ids = list(dict.fromkeys(r.get("dataset_id") for r in pack["trials"]))
    if kinds is None and pack.get("multi_dataset") and len(dataset_ids) > 1:
        parts = []
        for dataset_id in dataset_ids:
            base = pack.get("baselines", {}).get(dataset_id, {}).get("validation_metrics", {}).get("accuracy")
            subset = {
                **pack,
                "trials": [r for r in pack["trials"] if r.get("dataset_id") == dataset_id],
                "baseline": {**pack["baseline"], "score": base},
            }
            parts.append(f"Dataset {dataset_id}\n\n" + results_table(subset))
        return "\n\n".join(parts)
    t = TEXT[pack["language"]]
    if kinds == {"ablation"}:
        return ablation_table(pack)
    lines = [t["table"], "|" + "---|" * 9]
    b = pack["baseline"]
    if kinds is None and b.get("score") is not None:
        lines.append(
            f"| {t['baseline_row']} ({b.get('name')}) | — | baseline | — | — | {_fmt(b['score'])} | — | — | — |"
        )
    for r in pack["trials"]:
        if kinds is not None and r["trial_kind"] not in kinds:
            continue
        reps = r["cv_folds"] or r["seeds"]
        lines.append(
            f"| {r['id']} | {r['method_family']} | {r['trial_kind']} | {reps} | {r['metric']} | {_fmt(r['mean'])} | "
            f"{_fmt(r['std'])} | {_fmt(r['delta_vs_baseline'])} | {r['quality_status']} |"
        )
    return "\n".join(lines)


def ablation_table(pack):
    """Ablations against their own control trial; Δ vs baseline kept as a separate column."""
    t = TEXT[pack["language"]]
    lines = [t["ablation_table"], "|" + "---|" * 9]
    for r in pack["trials"]:
        if r["trial_kind"] != "ablation":
            continue
        control = r.get("ablation_control_id") or (pack["baseline"].get("name") or "baseline")
        if r.get("control_dataset_mismatch"):
            control = t["control_other_dataset"].format(c=control)
        # Without a control trial the control is the trial's own dataset baseline (mean - Δ vs baseline).
        own_baseline = (
            r["mean"] - r["delta_vs_baseline"]
            if r.get("mean") is not None and r.get("delta_vs_baseline") is not None
            else pack["baseline"].get("score")
        )
        control_mean = r.get("control_mean") if r.get("ablation_control_id") else own_baseline
        delta_c = r.get("delta_vs_control") if r.get("ablation_control_id") else r.get("delta_vs_baseline")
        factor = " ".join(str(r.get("manipulated_factor") or "—").split()).replace("|", "/")[:160]
        lines.append(
            f"| {r['id']} | {control} | {factor} | {_fmt(r['mean'])} | {_fmt(r['std'])} | {_fmt(control_mean)} | "
            f"{_fmt(delta_c)} | {_fmt(r['delta_vs_baseline'])} | {r['quality_status']} |"
        )
    return "\n".join(lines)


def statistics_table(pack):
    t = TEXT[pack["language"]]
    comps = (pack.get("statistics") or {}).get("comparisons") or []
    if not comps:
        return t["no_within_stats"] if pack.get("multi_dataset") and pack.get("cross_dataset") else t["no_stats"]
    lines = [t["stats_table"], "|" + "---|" * 8]
    for c in comps:
        p = "undefined (zero variance)" if c["p_value"] is None else _fmt(c["p_value"])
        lines.append(
            f"| {c['a']} − {c['b']} | {c['unit']} | {c['n']} | {_fmt(c['mean_diff'])} | "
            f"[{_fmt(c['ci95_low'])}, {_fmt(c['ci95_high'])}] | {c['test']} | {p} | {_fmt(c['sign_flip_p_value'])} |"
        )
    return "\n".join(lines) + "\n\n" + t["stats_caveat"]


def _short(value, limit=200):
    text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def trial_facts_lines(pack):
    t = TEXT[pack["language"]]
    lines = [t["facts_head"]]
    for r in pack["trials"]:
        cf = r.get("code_facts") or {}
        parts = []
        if cf.get("parsed"):
            parts.append(
                t["search_yes"].format(methods="/".join(cf["search_methods"]), grid=_short(cf["search_grids"] or "—"))
                if cf.get("hyperparameter_search")
                else t["search_no"]
            )
            folds = cf.get("internal_cv_folds") or []
            parts.append(
                (t["cv_code_yes"] + (f" (cv={'/'.join(map(str, folds))})" if folds else ""))
                if cf.get("cross_validation_in_code")
                else t["cv_code_no"]
            )
            if cf.get("preprocessing_steps"):
                parts.append(t["preproc"].format(steps=", ".join(cf["preprocessing_steps"])))
            params = {k: v for k, v in (cf.get("estimator_params") or {}).items() if v}
            if params:
                parts.append(t["params"].format(params=_short(params)))
        cv = r.get("cv") or {}
        parts.append(
            t["cv_eval"].format(k=cv.get("folds"), mean=_fmt(cv.get("mean")))
            if cv.get("status") == "completed"
            else t["cv_none"]
        )
        parts.append(t["seed_beh"].format(b=r.get("seed_behaviour")))
        if r.get("ablation_control_id"):
            parts.append(t["control"].format(c=r["ablation_control_id"]))
        if r.get("requirement_item"):
            parts.append(t["origin_requirement"].format(item=r["requirement_item"]))
        lines.append(f"- {r['id']} ({r['method_family']}): " + "; ".join(parts) + ".")
    return "\n".join(lines)


REFRAME_BLOCK_REASONS = ("no_dataset_for_reframed_question",)


def mandatory_limitations(pack):
    t = TEXT[pack["language"]]
    out = []
    if premise_limitation(pack):
        out.append(premise_limitation(pack))
    if no_target_dataset_statement(pack):
        out.append(no_target_dataset_statement(pack))
    if pack["is_exploratory"]:
        label = pack.get("exploratory_label") or t["exploratory"]
        out.append(f"{label}. {pack.get('exploratory_statement') or ''}".strip())
    for item in pack["rigor"].get("missing", []):
        out.append(f"{t['unmet']}: {item}")
    if pack["rigor"].get("enforced") and not pack["rigor"].get("missing"):
        out.append(t["rigor_met"])
    if pack["terminal_status"] == "blocked":
        out.append(t["partial"].format(reason=pack.get("blocked_reason")))
        if pack.get("blocked_reason") in REFRAME_BLOCK_REASONS:
            out.append(t[pack["blocked_reason"]])
    det = [r["id"] for r in pack["trials"] if r.get("seed_behaviour") == "deterministic_under_seeds"]
    if det:
        out.append(t["deterministic"].format(ids=", ".join(det)))
    for r in pack["trials"]:
        if r.get("ablation_confounds"):
            out.append(
                t["confounded"].format(
                    id=r["id"], c=r.get("ablation_control_id"), what="; ".join(r["ablation_confounds"])
                )
            )
    if not (pack.get("statistics") or {}).get("comparisons"):
        out.append(t["no_within_stats"] if pack.get("multi_dataset") and pack.get("cross_dataset") else t["no_stats"])
    if pack.get("multi_dataset"):
        out.append(
            t["dataset_sample"].format(
                n=len(pack["datasets"]), tested="" if pack.get("cross_dataset") else t["no_cross_test"]
            )
        )
    out.append(t["no_final_test"])
    return out


def fallback_prose(pack):
    """Template prose built from pack values only (used when no writer is available or it fails)."""
    vi = pack["language"] == "vi"
    valid = [r for r in pack["trials"] if r["valid"] and r["mean"] is not None]
    best = max(valid, key=lambda r: r["mean"]) if valid else None
    b = pack["baseline"]
    if best and b.get("score") is not None:
        res = (
            (
                f"Thử nghiệm tốt nhất [{best['id']}] ({best['method_family']}) đạt {best['metric']} trung bình "
                f"{best['mean']:.4f} so với baseline {b['score']:.4f} [{best['id']}]."
            )
            if vi
            else (
                f"The best valid trial [{best['id']}] ({best['method_family']}) reached mean {best['metric']} "
                f"{best['mean']:.4f} compared with the baseline score {b['score']:.4f} [{best['id']}]."
            )
        )
    else:
        res = TEXT[pack["language"]]["no_trials"]
    intro = pack.get("objective") or ""
    return {
        "title": (pack.get("objective") or "Research program report")[:150],
        "abstract": res,
        "introduction": intro,
        "related_work": "",
        "methods": "",
        "results": res,
        "ablation": "",
        "limitations": "",
        "conclusion": res,
    }


def assemble(pack, prose, title):
    lang = pack["language"]
    h, t = HEADINGS[lang], TEXT[lang]
    parts = [f"# {title or (pack.get('objective') or '')[:150]}", ""]

    def section(key, body_lines):
        parts.append(f"## {h[key]}")
        parts.append("")
        for line in body_lines:
            if line:
                parts.append(line)
                parts.append("")

    section("abstract", [prose.get("abstract")])
    section("introduction", ["\n\n".join(premise_lines(pack)), prose.get("introduction")])
    scope_label = {"other_dataset": t["scope_other"], "target_dataset": t["scope_target"]}
    lit = [
        f"- [{p['id']}] {p['title']} ({p['role']}"
        # Direct papers always report target-dataset results; only supporting papers carry a scope label.
        + (
            f", {scope_label[p['evidence_scope']]}"
            if p["role"] == "supporting" and p.get("evidence_scope") in scope_label
            else ""
        )
        + f"). {t['abstract_label']}: "
        + (f'"{_short(p["abstract_excerpt"], 300)}"' if p.get("abstract_excerpt") else t["no_abstract"])
        for p in pack["literature"]
    ]
    section(
        "related_work",
        [no_target_dataset_statement(pack), "\n".join(lit) if lit else t["no_lit"], prose.get("related_work")],
    )
    data_lines = [
        t["dataset"].format(
            name=d.get("name"),
            version=d.get("version"),
            train=d.get("train_rows"),
            val=d.get("validation_rows") if d.get("validation_rows") is not None else "—",
            feat=d.get("features"),
        )
        for d in pack["datasets"]
    ]
    seeds = sorted({r["cv_folds"] or r["seeds"] for r in pack["trials"]})
    metric = ", ".join(sorted({r["metric"] for r in pack["trials"]})) or "—"
    models = ", ".join(dict.fromkeys(r["method_family"] for r in pack["trials"])) or "—"
    section(
        "methods",
        [
            "\n".join(data_lines),
            t["models"].format(models=models, baseline=pack["baseline"].get("name")),
            t["protocol"].format(metric=metric, seeds=", ".join(map(str, seeds)) or "—"),
            trial_facts_lines(pack) if pack["trials"] else "",
            prose.get("methods"),
        ],
    )
    section(
        "results",
        [
            results_table(pack) if pack["trials"] else t["no_trials"],
            statistics_table(pack) if pack["trials"] else "",
            multi_dataset_tables(pack),
            prose.get("results"),
        ],
    )
    has_ablation = any(r["trial_kind"] == "ablation" for r in pack["trials"]) or any(
        i["item"] == "ablation_trials" and i["observed"] for i in pack["rigor"].get("items", [])
    )
    abl_ids = next((i["detail"] for i in pack["rigor"].get("items", []) if i["item"] == "ablation_trials"), []) or []
    if abl_ids:
        for r in pack["trials"]:
            if r["id"] in abl_ids:
                r["trial_kind"] = "ablation"
    section(
        "ablation",
        [
            results_table(pack, kinds={"ablation"}) if has_ablation or abl_ids else t["no_ablation"],
            prose.get("ablation"),
        ],
    )
    section("limitations", ["\n".join(f"- {x}" for x in mandatory_limitations(pack)), prose.get("limitations")])
    section("conclusion", [prose.get("conclusion")])
    return "\n".join(parts).rstrip() + "\n"


def compose(pack, prose=None, *, source="fallback_template", error=None, citation_verdicts=None):
    if prose is None:
        prose, source = fallback_prose(pack), "fallback_template"
    kept, title, validation = validate_prose(prose, pack, citation_verdicts)
    validation.update(prose_source=source, writer_error=error, language=pack["language"])
    # Advisor premise prose (deterministic Premise section, report conclusion) is sanitized in the pack.
    validation["unverified_attribution"] = [
        {"section": "premise_assessment", **h} for h in (pack.get("premise") or {}).get("unverified_attributions", [])
    ] + validation["unverified_attribution"]
    return {"manuscript": assemble(pack, kept, title), "validation": validation, "evidence_pack": pack}


CITATION_CHECK_TIMEOUT_S = 150


async def synthesize(program, report, catalog, writer=None, citation_invoke=None):
    """Return {"manuscript": markdown, "validation": summary, "evidence_pack": pack}."""
    pack = build_evidence_pack(program, report, catalog)
    if writer is None:
        return compose(pack)
    try:
        raw = await writer(pack)
        prose = raw.model_dump() if hasattr(raw, "model_dump") else dict(raw)
    except Exception as exc:  # prose is optional; the code-built sections remain
        return compose(pack, error=type(exc).__name__)
    check_error = None
    try:
        verdicts = await asyncio.wait_for(
            check_citations(prose, pack, citation_invoke, job_id=program.get("program_id")), CITATION_CHECK_TIMEOUT_S
        )
    except Exception as exc:  # noqa: BLE001 - fail closed per citation: every citation stays "unchecked"
        verdicts, check_error = {}, type(exc).__name__
    out = compose(pack, prose, source="llm", citation_verdicts=verdicts)
    out["validation"]["citation_check_error"] = check_error
    return out


def multi_dataset_tables(pack):
    """Code-built cross-dataset and dataset-properties tables (multi-dataset programs only)."""
    comparisons = pack.get("cross_dataset", [])
    properties = pack.get("dataset_properties", {})
    if not pack.get("multi_dataset"):
        return ""
    lines = [
        "Cross-dataset comparison. Selection rule: per method family and dataset, the first valid main trial "
        "in trial order (chosen without looking at scores); validation accuracy; ablation and analysis trials "
        "excluded. Test: exact two-sided sign test over datasets (ties excluded); n = number of datasets.",
        "",
    ]
    if comparisons:
        lines += [
            "| Test ID | A − B | n datasets | Wins | Losses | Ties | Mean diff | Sign-test p |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for c in comparisons:
            lines.append(
                f"| {c['id']} | {c['a']} − {c['b']} | {c['n']} | {c['wins']} | {c['losses']} | "
                f"{c['ties']} | {_fmt(c['mean_diff'])} | {_fmt(c['p_value'])} |"
            )
    else:
        lines.append("No cross-dataset statistical test was performed.")
    if properties:
        lines += [
            "",
            "Dataset properties (train split only).",
            "",
            "| Dataset | Train rows | Features | Class balance | Near-zero MI fraction | Mean abs correlation | "
            "Rotation Δ (RF / MLP) |",
            "|---|---|---|---|---|---|---|",
        ]
        for dataset_id, d in properties.items():
            if d.get("status") == "unavailable":
                lines.append(f"| {dataset_id} | unavailable: {d.get('reason')} | | | | | |")
                continue
            balance = ", ".join(f"{k}: {v:.3f}" for k, v in (d.get("class_balance") or {}).items())
            delta = (d.get("rotation_probe") or {}).get("mean_rotation_delta")
            rot = (
                " / ".join(_fmt(delta.get(k)) for k in ("RandomForestClassifier", "MLPClassifier"))
                if isinstance(delta, dict)
                else "not run"
            )
            lines.append(
                f"| {dataset_id} | {d.get('n_rows')} | {d.get('n_features')} | {balance} | "
                f"{_fmt(d.get('near_zero_mi_fraction'))} | {_fmt(d.get('mean_abs_correlation'))} | {rot} |"
            )
    return "\n".join(lines)
