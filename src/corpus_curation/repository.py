"""Transactional protocol, screening, provenance and corpus persistence."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select, text, update

from src.db.research_models import (
    ResearchCorpusPaper,
    ResearchCorpusVersion,
    ResearchCurrentScreeningDecision,
    ResearchProtocolVersion,
    ResearchScreeningDecision,
    ResearchSearchRun,
    ResearchSearchRunResult,
    ScientificPaper,
    ScientificPaperChunk,
    ScientificPaperContent,
)
from src.db.session import session_scope
from src.services.repositories.research_corpus import canonical_json, new_id, sha256

REASON_CODES = frozenset(
    {
        "DUPLICATE",
        "MISSING_TITLE",
        "MISSING_ABSTRACT",
        "OUT_OF_YEAR_RANGE",
        "LANGUAGE_NOT_ALLOWED",
        "WRONG_DOMAIN",
        "WRONG_METHOD",
        "NO_EMPIRICAL_EVALUATION",
        "WRONG_PUBLICATION_TYPE",
        "FULL_TEXT_UNAVAILABLE",
        "FULL_TEXT_INELIGIBLE",
        "INSUFFICIENT_INFORMATION",
        "OTHER_REVIEWER_REASON",
    }
)


class CorpusCurationRepository:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def create_protocol(self, *, project_id: str, actor_id: str, values: dict[str, Any]) -> dict[str, Any]:
        criteria = list(values["inclusion_criteria"]) + list(values["exclusion_criteria"])
        criterion_ids = [str(item.get("criterion_id") or "").strip() for item in criteria]
        if any(not item for item in criterion_ids) or len(set(criterion_ids)) != len(criterion_ids):
            raise ValueError("Every criterion requires a unique criterion_id")
        snapshot = {
            "research_question": " ".join(values["research_question"].split()),
            "search_queries": [" ".join(item.split()) for item in values["search_queries"]],
            "inclusion_criteria": values["inclusion_criteria"],
            "exclusion_criteria": values["exclusion_criteria"],
            "year_from": values.get("year_from"),
            "year_to": values.get("year_to"),
            "languages": sorted({item.casefold() for item in values["languages"]}),
            "source_names": sorted({item.casefold() for item in values["source_names"]}),
            "review_mode": values["review_mode"],
        }
        digest = sha256(canonical_json(snapshot))
        with session_scope(self.database_url) as session:
            existing = session.execute(
                select(ResearchProtocolVersion).where(
                    ResearchProtocolVersion.project_id == project_id,
                    ResearchProtocolVersion.content_hash == digest,
                )
            ).scalar_one_or_none()
            if existing:
                return self._protocol_row(existing)
            number = session.execute(
                select(func.coalesce(func.max(ResearchProtocolVersion.version_number), 0) + 1).where(
                    ResearchProtocolVersion.project_id == project_id
                )
            ).scalar_one()
            parent = session.execute(
                select(ResearchProtocolVersion)
                .where(
                    ResearchProtocolVersion.project_id == project_id,
                )
                .order_by(ResearchProtocolVersion.version_number.desc())
                .limit(1)
            ).scalar_one_or_none()
            protocol = ResearchProtocolVersion(
                protocol_version_id=new_id("protocol"),
                project_id=project_id,
                parent_protocol_version_id=parent.protocol_version_id if parent else None,
                version_number=number,
                research_question=snapshot["research_question"],
                search_queries_json=snapshot["search_queries"],
                inclusion_criteria_json=snapshot["inclusion_criteria"],
                exclusion_criteria_json=snapshot["exclusion_criteria"],
                year_from=snapshot["year_from"],
                year_to=snapshot["year_to"],
                languages_json=snapshot["languages"],
                source_names_json=snapshot["source_names"],
                review_mode=snapshot["review_mode"],
                status="draft",
                content_hash=digest,
                created_by=actor_id,
            )
            session.add(protocol)
            session.flush()
            return self._protocol_row(protocol)

    def list_protocols(self, *, project_id: str) -> list[dict[str, Any]]:
        with session_scope(self.database_url) as session:
            rows = (
                session.execute(
                    select(ResearchProtocolVersion)
                    .where(ResearchProtocolVersion.project_id == project_id)
                    .order_by(ResearchProtocolVersion.version_number.desc())
                )
                .scalars()
                .all()
            )
            return [self._protocol_row(row) for row in rows]

    def protocol(self, *, project_id: str, protocol_version_id: str, locked: bool = False) -> dict[str, Any] | None:
        with session_scope(self.database_url) as session:
            statement = select(ResearchProtocolVersion).where(
                ResearchProtocolVersion.project_id == project_id,
                ResearchProtocolVersion.protocol_version_id == protocol_version_id,
            )
            if locked:
                statement = statement.where(ResearchProtocolVersion.status == "locked")
            row = session.execute(statement).scalar_one_or_none()
            return self._protocol_row(row) if row else None

    def lock_protocol(self, *, project_id: str, protocol_version_id: str) -> dict[str, Any]:
        with session_scope(self.database_url) as session:
            protocol = session.execute(
                select(ResearchProtocolVersion)
                .where(
                    ResearchProtocolVersion.project_id == project_id,
                    ResearchProtocolVersion.protocol_version_id == protocol_version_id,
                )
                .with_for_update()
            ).scalar_one_or_none()
            if protocol is None:
                raise ValueError("Protocol was not found in the project")
            if protocol.status == "draft":
                session.execute(
                    update(ResearchProtocolVersion)
                    .where(
                        ResearchProtocolVersion.project_id == project_id,
                        ResearchProtocolVersion.status == "locked",
                        ResearchProtocolVersion.protocol_version_id != protocol_version_id,
                    )
                    .values(status="superseded")
                )
                protocol.status = "locked"
            elif protocol.status != "locked":
                raise ValueError("A superseded protocol cannot be locked again")
            return self._protocol_row(protocol)

    def record_search(
        self,
        *,
        job_id: str,
        protocol_version_id: str,
        source_name: str,
        query: str,
        results: list[dict[str, Any]],
        resolved: list[dict[str, Any]],
    ) -> str:
        search_run_id = new_id("search_run")
        with session_scope(self.database_url) as session:
            run = ResearchSearchRun(
                search_run_id=search_run_id,
                corpus_curation_job_id=job_id,
                protocol_version_id=protocol_version_id,
                source_name=source_name,
                query_text=query,
                query_hash=sha256(query),
                params_json={},
                raw_result_count=len(results),
                status="completed",
                completed_at=datetime.now(UTC),
            )
            session.add(run)
            session.flush()
            for rank, (raw, outcome) in enumerate(zip(results, resolved, strict=True)):
                session.add(
                    ResearchSearchRunResult(
                        search_result_id=new_id("search_result"),
                        search_run_id=search_run_id,
                        source_record_id=str(raw.get("paper_id") or raw.get("doi") or f"rank:{rank}"),
                        source_record_hash=sha256(canonical_json(raw)),
                        raw_metadata_json=raw,
                        rank_in_result=rank,
                        raw_score=raw.get("relevance_score"),
                        resolved_paper_id=outcome.get("paper_id"),
                        normalization_status=outcome["normalization_status"],
                        dedup_action=outcome.get("dedup_action"),
                        normalization_reason=outcome.get("normalization_reason"),
                    )
                )
        return search_run_id

    def append_decision(
        self,
        *,
        project_id: str,
        protocol_version_id: str,
        paper_id: str,
        stage: str,
        decision: str,
        reason_codes: list[str],
        criterion_results: list[dict[str, Any]],
        evidence_quote: str | None,
        decision_source: str,
        actor_id: str,
        expected_current_decision_id: str | None = None,
        confidence: float | None = None,
    ) -> dict[str, Any]:
        unknown_reasons = set(reason_codes) - REASON_CODES
        if unknown_reasons:
            raise ValueError(f"Unknown screening reason codes: {sorted(unknown_reasons)}")
        with session_scope(self.database_url) as session:
            protocol = session.get(ResearchProtocolVersion, protocol_version_id)
            paper = session.get(ScientificPaper, paper_id)
            if protocol is None or protocol.project_id != project_id or protocol.status != "locked" or paper is None:
                raise ValueError("A locked project protocol and paper are required")
            known_criteria = {
                str(item["criterion_id"])
                for item in protocol.inclusion_criteria_json + protocol.exclusion_criteria_json
            }
            supplied_criteria = {str(item.get("criterion_id") or "") for item in criterion_results}
            if not supplied_criteria.issubset(known_criteria):
                raise ValueError("Screening decision references an unknown criterion_id")
            source_text = self._stage_text(session, paper, stage)
            if evidence_quote and evidence_quote not in source_text:
                raise ValueError("Screening evidence quote is not an exact source span")
            key = {
                "project_id": project_id,
                "protocol_version_id": protocol_version_id,
                "paper_id": paper_id,
                "stage": stage,
            }
            current = session.execute(
                select(ResearchCurrentScreeningDecision)
                .where(
                    ResearchCurrentScreeningDecision.project_id == project_id,
                    ResearchCurrentScreeningDecision.protocol_version_id == protocol_version_id,
                    ResearchCurrentScreeningDecision.paper_id == paper_id,
                    ResearchCurrentScreeningDecision.stage == stage,
                )
                .with_for_update()
            ).scalar_one_or_none()
            actual_current = current.screening_decision_id if current else None
            if expected_current_decision_id is not None and expected_current_decision_id != actual_current:
                raise ValueError("Screening current pointer changed; reload before overriding")
            row = ResearchScreeningDecision(
                screening_decision_id=new_id("screening"),
                **key,
                decision=decision,
                reason_codes_json=reason_codes,
                criterion_results_json=criterion_results,
                evidence_quote=evidence_quote,
                decision_source=decision_source,
                confidence=confidence,
                supersedes_decision_id=actual_current,
                created_by=actor_id,
            )
            session.add(row)
            session.flush()
            if current is None:
                session.add(ResearchCurrentScreeningDecision(**key, screening_decision_id=row.screening_decision_id))
            else:
                current.screening_decision_id = row.screening_decision_id
                current.updated_at = datetime.now(UTC)
            return self._decision_row(row)

    def screening_queue(self, *, project_id: str, job_id: str) -> list[dict[str, Any]]:
        with session_scope(self.database_url) as session:
            job_protocol = session.execute(
                select(ResearchSearchRun.protocol_version_id)
                .where(ResearchSearchRun.corpus_curation_job_id == job_id)
                .limit(1)
            ).scalar_one_or_none()
            if job_protocol is None:
                return []
            rows = session.execute(
                select(ResearchScreeningDecision, ScientificPaper)
                .join(
                    ResearchCurrentScreeningDecision,
                    ResearchCurrentScreeningDecision.screening_decision_id
                    == ResearchScreeningDecision.screening_decision_id,
                )
                .join(ScientificPaper, ScientificPaper.paper_id == ResearchScreeningDecision.paper_id)
                .where(
                    ResearchScreeningDecision.project_id == project_id,
                    ResearchScreeningDecision.protocol_version_id == job_protocol,
                    ResearchScreeningDecision.decision == "maybe",
                )
                .order_by(ScientificPaper.title)
            ).all()
            return [
                {**self._decision_row(decision), "title": paper.title, "abstract": paper.abstract}
                for decision, paper in rows
            ]

    def build_corpus(self, *, project_id: str, protocol_version_id: str, job_id: str, actor_id: str) -> dict[str, Any]:
        with session_scope(self.database_url) as session:
            maybe_count = session.execute(
                select(func.count())
                .select_from(ResearchScreeningDecision)
                .join(
                    ResearchCurrentScreeningDecision,
                    ResearchCurrentScreeningDecision.screening_decision_id
                    == ResearchScreeningDecision.screening_decision_id,
                )
                .where(
                    ResearchScreeningDecision.project_id == project_id,
                    ResearchScreeningDecision.protocol_version_id == protocol_version_id,
                    ResearchScreeningDecision.decision == "maybe",
                )
            ).scalar_one()
            if maybe_count:
                raise ValueError("Screening review is still required")
            decisions = (
                session.execute(
                    select(ResearchScreeningDecision)
                    .join(
                        ResearchCurrentScreeningDecision,
                        ResearchCurrentScreeningDecision.screening_decision_id
                        == ResearchScreeningDecision.screening_decision_id,
                    )
                    .where(
                        ResearchScreeningDecision.project_id == project_id,
                        ResearchScreeningDecision.protocol_version_id == protocol_version_id,
                        ResearchScreeningDecision.stage == "abstract",
                        ResearchScreeningDecision.decision == "include",
                    )
                    .order_by(ResearchScreeningDecision.paper_id)
                )
                .scalars()
                .all()
            )
            if not decisions:
                raise ValueError("No eligible papers remain after screening")
            members: list[tuple[ResearchScreeningDecision, ScientificPaperContent, Any]] = []
            for decision in decisions:
                content = session.execute(
                    select(ScientificPaperContent)
                    .where(
                        ScientificPaperContent.paper_id == decision.paper_id,
                        ScientificPaperContent.content_scope == "abstract",
                    )
                    .order_by(ScientificPaperContent.created_at.desc())
                    .limit(1)
                ).scalar_one_or_none()
                if content is None:
                    raise ValueError("Included paper has no durable abstract content")
                from src.db.research_models import ScientificContentPolicy

                policy = session.execute(
                    select(ScientificContentPolicy)
                    .where(
                        ScientificContentPolicy.content_id == content.content_id,
                        ScientificContentPolicy.status == "active",
                        (
                            (ScientificContentPolicy.owner_project_id == project_id)
                            | (ScientificContentPolicy.knowledge_scope == "shared")
                        ),
                    )
                    .order_by(ScientificContentPolicy.knowledge_scope.desc())
                    .limit(1)
                ).scalar_one_or_none()
                if policy is None:
                    raise ValueError("Included content has no authorized active policy")
                members.append((decision, content, policy))
            payload = sorted(
                [
                    {
                        "paper_id": decision.paper_id,
                        "content_id": content.content_id,
                        "content_policy_id": policy.content_policy_id,
                        "content_hash": content.content_hash,
                        "screening_decision_id": decision.screening_decision_id,
                    }
                    for decision, content, policy in members
                ],
                key=lambda item: item["paper_id"],
            )
            corpus_hash = sha256(canonical_json(payload))
            session.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:scope))"),
                {"scope": f"corpus_seal:{project_id}:{corpus_hash}"},
            ).scalar_one()
            session.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:scope))"),
                {"scope": f"corpus_version:{project_id}"},
            ).scalar_one()
            existing = session.execute(
                select(ResearchCorpusVersion).where(
                    ResearchCorpusVersion.project_id == project_id,
                    ResearchCorpusVersion.corpus_hash == corpus_hash,
                )
            ).scalar_one_or_none()
            if existing:
                return self._corpus_row(existing)
            number = session.execute(
                select(func.coalesce(func.max(ResearchCorpusVersion.version_number), 0) + 1).where(
                    ResearchCorpusVersion.project_id == project_id
                )
            ).scalar_one()
            raw_count = session.execute(
                select(func.coalesce(func.sum(ResearchSearchRun.raw_result_count), 0)).where(
                    ResearchSearchRun.corpus_curation_job_id == job_id
                )
            ).scalar_one()
            corpus = ResearchCorpusVersion(
                corpus_version_id=new_id("corpus"),
                project_id=project_id,
                protocol_version_id=protocol_version_id,
                version_number=number,
                origin="curated",
                content_scope="abstract",
                status="building",
                included_count=len(members),
                flow_counts_json={"identified": int(raw_count), "included": len(members)},
                created_by_job_id=job_id,
                created_by=actor_id,
            )
            session.add(corpus)
            session.flush()
            for decision, content, policy in members:
                session.add(
                    ResearchCorpusPaper(
                        corpus_version_id=corpus.corpus_version_id,
                        paper_id=decision.paper_id,
                        content_id=content.content_id,
                        content_policy_id=policy.content_policy_id,
                        screening_decision_id=decision.screening_decision_id,
                        review_status="valid",
                        content_scope="abstract",
                        content_hash=content.content_hash,
                    )
                )
            session.flush()
            corpus.corpus_hash = corpus_hash
            corpus.status = "ready"
            corpus.queryable = True
            return self._corpus_row(corpus)

    def list_corpora(self, *, project_id: str) -> list[dict[str, Any]]:
        with session_scope(self.database_url) as session:
            rows = (
                session.execute(
                    select(ResearchCorpusVersion)
                    .where(ResearchCorpusVersion.project_id == project_id)
                    .order_by(ResearchCorpusVersion.version_number.desc())
                )
                .scalars()
                .all()
            )
            return [self._corpus_row(row) for row in rows]

    def corpus(self, *, project_id: str, corpus_version_id: str) -> dict[str, Any] | None:
        with session_scope(self.database_url) as session:
            corpus = session.get(ResearchCorpusVersion, corpus_version_id)
            if corpus is None or corpus.project_id != project_id:
                return None
            result = self._corpus_row(corpus)
            result["papers"] = [
                dict(row)
                for row in session.execute(
                    select(ResearchCorpusPaper.__table__)
                    .where(ResearchCorpusPaper.corpus_version_id == corpus_version_id)
                    .order_by(ResearchCorpusPaper.paper_id)
                )
                .mappings()
                .all()
            ]
            return result

    @staticmethod
    def _stage_text(session: Any, paper: ScientificPaper, stage: str) -> str:
        if stage == "title":
            return paper.title
        if stage == "abstract":
            return paper.abstract or ""
        rows = (
            session.execute(
                select(ScientificPaperChunk.chunk_text)
                .where(ScientificPaperChunk.paper_id == paper.paper_id)
                .order_by(ScientificPaperChunk.chunk_index)
            )
            .scalars()
            .all()
        )
        return "\n".join(rows)

    @staticmethod
    def _protocol_row(row: ResearchProtocolVersion) -> dict[str, Any]:
        return {column.name: getattr(row, column.name) for column in row.__table__.columns}

    @staticmethod
    def _decision_row(row: ResearchScreeningDecision) -> dict[str, Any]:
        return {column.name: getattr(row, column.name) for column in row.__table__.columns}

    @staticmethod
    def _corpus_row(row: ResearchCorpusVersion) -> dict[str, Any]:
        return {column.name: getattr(row, column.name) for column in row.__table__.columns}
