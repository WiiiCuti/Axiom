"""Protocol-driven curation workflow, isolated from the legacy review graph."""

from __future__ import annotations

from typing import Any, Protocol

from sqlalchemy import or_, select

from src.corpus_curation.repository import CorpusCurationRepository
from src.db.research_models import ScientificPaper
from src.db.session import session_scope
from src.services.academic_search import AcademicSearchService
from src.services.repositories.research_corpus import ResearchContentRepository, normalized_title
from src.shared_knowledge.shared_graph_repository import SharedGraphRepository


class SearchProvider(Protocol):
    async def search(self, topic: str, max_results: int) -> tuple[list[dict[str, Any]], list[str]]: ...


class CorpusCurationService:
    def __init__(
        self,
        database_url: str,
        search_provider: SearchProvider | None = None,
    ) -> None:
        self.database_url = database_url
        self.repository = CorpusCurationRepository(database_url)
        self.content = ResearchContentRepository(database_url)
        self.shared = SharedGraphRepository(database_url)
        self.search_provider = search_provider or AcademicSearchService()

    def enqueue(
        self,
        *,
        project_id: str,
        protocol_version_id: str,
        actor_id: str,
        max_results_per_query: int,
        shared_graph_version_id: str | None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        protocol = self.repository.protocol(project_id=project_id, protocol_version_id=protocol_version_id, locked=True)
        if protocol is None:
            raise ValueError("Curation requires a locked protocol")
        input_json = {
            "protocol_version_id": protocol_version_id,
            "max_results_per_query": max_results_per_query,
            "shared_graph_version_id": shared_graph_version_id,
        }
        return self.content.create_workflow_job(
            project_id=project_id,
            requested_by=actor_id,
            job_type="corpus_curation",
            dedupe_key=protocol_version_id,
            input_json=input_json,
            checkpoint_thread_id=f"curation:{project_id}:{protocol_version_id}",
            idempotency_key=idempotency_key,
        )

    async def run_job(
        self,
        *,
        job_id: str,
        project_id: str,
        protocol_version_id: str,
        actor_id: str,
        max_results_per_query: int,
        shared_graph_version_id: str | None,
    ) -> dict[str, Any]:
        self.content.set_workflow_status(job_id=job_id, status="running")
        try:
            protocol = self.repository.protocol(
                project_id=project_id, protocol_version_id=protocol_version_id, locked=True
            )
            if protocol is None:
                raise ValueError("Curation requires a locked protocol")
            candidates: dict[str, dict[str, Any]] = {}
            identity_map: dict[tuple[Any, ...], str] = {}
            for query in protocol["search_queries_json"]:
                results, _warnings = await self.search_provider.search(query, max_results_per_query)
                resolved = self._normalize_results(
                    project_id=project_id,
                    job_id=job_id,
                    results=results,
                    discovered_via="openalex_search",
                    candidates=candidates,
                    identity_map=identity_map,
                )
                self.repository.record_search(
                    job_id=job_id,
                    protocol_version_id=protocol_version_id,
                    source_name="openalex",
                    query=query,
                    results=results,
                    resolved=resolved,
                )
                if shared_graph_version_id:
                    shared_results = self.shared.search_library(
                        shared_graph_version_id=shared_graph_version_id,
                        query=query,
                        limit=max_results_per_query,
                    )
                    shared_resolved = self._normalize_results(
                        project_id=project_id,
                        job_id=job_id,
                        results=shared_results,
                        discovered_via="shared_library",
                        candidates=candidates,
                        identity_map=identity_map,
                    )
                    self.repository.record_search(
                        job_id=job_id,
                        protocol_version_id=protocol_version_id,
                        source_name="shared_library",
                        query=query,
                        results=shared_results,
                        resolved=shared_resolved,
                    )
            if not candidates:
                raise ValueError("Search produced no normalized public papers")
            for paper in candidates.values():
                self._screen_paper(project_id=project_id, protocol=protocol, paper=paper, actor_id=actor_id)
            queue = self.repository.screening_queue(project_id=project_id, job_id=job_id)
            if queue:
                self.content.set_workflow_status(job_id=job_id, status="hitl_waiting")
                return {"job_id": job_id, "status": "hitl_waiting", "screening_queue_count": len(queue)}
            return self._finalize(
                job_id=job_id,
                project_id=project_id,
                protocol_version_id=protocol_version_id,
                actor_id=actor_id,
            )
        except Exception as exc:
            self.content.fail_or_requeue_workflow(job_id=job_id, error_code=type(exc).__name__, error_detail=str(exc))
            raise

    def submit_decision(
        self,
        *,
        job_id: str,
        project_id: str,
        actor_id: str,
        values: dict[str, Any],
    ) -> dict[str, Any]:
        job = self.content.workflow_job(project_id=project_id, job_id=job_id)
        if job is None or job["job_type"] != "corpus_curation" or job["status"] != "hitl_waiting":
            raise ValueError("Curation job is not waiting for screening review")
        protocol_version_id = str(job["input_json"]["protocol_version_id"])
        decision = self.repository.append_decision(
            project_id=project_id,
            protocol_version_id=protocol_version_id,
            paper_id=values["paper_id"],
            stage=values["stage"],
            decision=values["decision"],
            reason_codes=values["reason_codes"],
            criterion_results=values["criterion_results"],
            evidence_quote=values.get("evidence_quote"),
            decision_source="reviewer",
            actor_id=actor_id,
            expected_current_decision_id=values.get("expected_current_decision_id"),
        )
        queue = self.repository.screening_queue(project_id=project_id, job_id=job_id)
        if queue:
            return {
                "job_id": job_id,
                "status": "hitl_waiting",
                "decision": decision,
                "screening_queue_count": len(queue),
            }
        finalized = self._finalize(
            job_id=job_id,
            project_id=project_id,
            protocol_version_id=protocol_version_id,
            actor_id=actor_id,
        )
        return {**finalized, "decision": decision}

    def _normalize_results(
        self,
        *,
        project_id: str,
        job_id: str,
        results: list[dict[str, Any]],
        discovered_via: str,
        candidates: dict[str, dict[str, Any]],
        identity_map: dict[tuple[Any, ...], str],
    ) -> list[dict[str, Any]]:
        outcomes: list[dict[str, Any]] = []
        for raw in results:
            paper_id = str(raw.get("paper_id") or "").strip()
            title = " ".join(str(raw.get("title") or "").split())
            if not paper_id or not title:
                outcomes.append({"normalization_status": "rejected", "normalization_reason": "missing identity"})
                continue
            identity = self._identity(raw)
            canonical_id = identity_map.get(identity) or self._existing_paper_id(raw) or paper_id
            duplicate = canonical_id in candidates or identity in identity_map
            normalized = {**raw, "paper_id": canonical_id, "title": title}
            identity_map[identity] = canonical_id
            if not duplicate:
                self.content.persist_bibliographic_paper(
                    project_id=project_id,
                    paper=normalized,
                    discovered_via=discovered_via,
                    first_seen_in_job=job_id,
                )
                abstract = " ".join(str(normalized.get("abstract") or "").split())
                if abstract and discovered_via != "shared_library":
                    self.content.persist_public_content(
                        project_id=project_id,
                        actor_id=self._job_actor(project_id, job_id),
                        paper=normalized,
                        text=abstract,
                        source_url=str(normalized.get("url") or ""),
                        source_type="openalex_abstract",
                        content_scope="abstract",
                        discovered_via=discovered_via,
                        first_seen_in_job=job_id,
                    )
                candidates[canonical_id] = normalized
            outcomes.append(
                {
                    "paper_id": canonical_id,
                    "normalization_status": "resolved",
                    "dedup_action": "duplicate_skipped"
                    if duplicate
                    else ("merged_existing" if canonical_id != paper_id else "new"),
                    "normalization_reason": "deterministic identity precedence",
                }
            )
        return outcomes

    def _screen_paper(
        self,
        *,
        project_id: str,
        protocol: dict[str, Any],
        paper: dict[str, Any],
        actor_id: str,
    ) -> None:
        title_decision, title_reasons = "include", []
        year = paper.get("year") or paper.get("publication_year")
        language = str(paper.get("language") or "").casefold()
        if year is not None and (
            (protocol["year_from"] is not None and int(year) < protocol["year_from"])
            or (protocol["year_to"] is not None and int(year) > protocol["year_to"])
        ):
            title_decision, title_reasons = "exclude", ["OUT_OF_YEAR_RANGE"]
        elif protocol["languages_json"] and not language:
            title_decision, title_reasons = "maybe", ["INSUFFICIENT_INFORMATION"]
        elif protocol["languages_json"] and language not in protocol["languages_json"]:
            title_decision, title_reasons = "exclude", ["LANGUAGE_NOT_ALLOWED"]
        self.repository.append_decision(
            project_id=project_id,
            protocol_version_id=protocol["protocol_version_id"],
            paper_id=paper["paper_id"],
            stage="title",
            decision=title_decision,
            reason_codes=title_reasons,
            criterion_results=[],
            evidence_quote=paper["title"],
            decision_source="rule",
            actor_id=actor_id,
        )
        abstract = str(paper.get("abstract") or "")
        if title_decision == "exclude":
            abstract_decision, abstract_reasons = "exclude", title_reasons
        elif not abstract:
            abstract_decision, abstract_reasons = "maybe", ["MISSING_ABSTRACT"]
        elif protocol["inclusion_criteria_json"] or protocol["exclusion_criteria_json"]:
            abstract_decision, abstract_reasons = "maybe", ["INSUFFICIENT_INFORMATION"]
        else:
            abstract_decision, abstract_reasons = "include", []
        self.repository.append_decision(
            project_id=project_id,
            protocol_version_id=protocol["protocol_version_id"],
            paper_id=paper["paper_id"],
            stage="abstract",
            decision=abstract_decision,
            reason_codes=abstract_reasons,
            criterion_results=[],
            evidence_quote=abstract if abstract else None,
            decision_source="rule",
            actor_id=actor_id,
        )

    def _finalize(
        self,
        *,
        job_id: str,
        project_id: str,
        protocol_version_id: str,
        actor_id: str,
    ) -> dict[str, Any]:
        corpus = self.repository.build_corpus(
            project_id=project_id,
            protocol_version_id=protocol_version_id,
            job_id=job_id,
            actor_id=actor_id,
        )
        self.content.set_workflow_status(
            job_id=job_id,
            status="completed",
            result_resource_type="corpus_version",
            result_resource_id=corpus["corpus_version_id"],
        )
        return {"job_id": job_id, "status": "completed", **corpus}

    def _existing_paper_id(self, paper: dict[str, Any]) -> str | None:
        paper_id = str(paper.get("paper_id") or "")
        doi = str(paper.get("doi") or "").strip().casefold()
        title = normalized_title(str(paper.get("title") or ""))
        year = paper.get("year") or paper.get("publication_year")
        with session_scope(self.database_url) as session:
            conditions = [ScientificPaper.openalex_id == paper_id]
            if doi:
                conditions.append(ScientificPaper.doi_normalized == doi)
            if title and year is not None:
                conditions.append(
                    (ScientificPaper.title_normalized == title) & (ScientificPaper.publication_year == int(year))
                )
            return session.execute(
                select(ScientificPaper.paper_id).where(or_(*conditions)).limit(1)
            ).scalar_one_or_none()

    @staticmethod
    def _identity(paper: dict[str, Any]) -> tuple[Any, ...]:
        paper_id = str(paper.get("paper_id") or "").strip()
        if paper_id:
            return ("openalex", paper_id.casefold())
        doi = str(paper.get("doi") or "").strip().casefold()
        if doi:
            return ("doi", doi)
        return (
            "title_year",
            normalized_title(str(paper.get("title") or "")),
            paper.get("year") or paper.get("publication_year"),
        )

    def _job_actor(self, project_id: str, job_id: str) -> str:
        job = self.content.workflow_job(project_id=project_id, job_id=job_id)
        if job is None:
            raise ValueError("Curation workflow job was not found")
        return str(job["requested_by"])
