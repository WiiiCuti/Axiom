"""Axiom research corpus module."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from sqlalchemy import func, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.config import get_settings
from src.db.research_models import (
    ResearchCorpusPaper,
    ResearchCorpusVersion,
    ResearchPaperProjectAnnotation,
    ResearchWorkflowJob,
    ScientificContentPolicy,
    ScientificPaper,
    ScientificPaperChunk,
    ScientificPaperContent,
)
from src.db.session import session_scope
from src.services.repositories.database import run_migrations

WORKFLOW_TYPES = frozenset(
    {
        "corpus_import",
        "corpus_curation",
        "graph_build",
        "knowledge_promotion",
        "discovery",
        "artifact_generation",
        "experiment",
    }
)
CONTENT_SCOPES = frozenset({"abstract", "full_text"})
SOURCE_TYPES = frozenset({"openalex_abstract", "oa_pdf", "oa_html", "oa_xml", "stored"})
POLICY_SCOPES = frozenset({"private", "project", "shared"})


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def normalize_text_with_source_offsets(value: str) -> tuple[str, list[int | None]]:
    """Normalize text and retain the original offset of each kept character."""
    output: list[str] = []
    source_offsets: list[int | None] = []
    source_start = 0
    for raw_line in value.splitlines(keepends=True):
        line = raw_line.rstrip("\r\n")
        stripped = line.strip()
        if stripped:
            if output:
                output.append("\n")
                source_offsets.append(None)
            leading = len(line) - len(line.lstrip())
            output.extend(stripped)
            source_offsets.extend(range(source_start + leading, source_start + leading + len(stripped)))
        source_start += len(raw_line)
    return "".join(output), source_offsets


def normalize_text(value: str) -> str:
    return normalize_text_with_source_offsets(value)[0]


def normalized_title(value: str) -> str:
    return " ".join(value.casefold().split())


def chunk_text(text: str, *, chunk_chars: int, overlap_chars: int) -> list[tuple[int, int, str]]:
    """Return deterministic, non-empty character chunks with absolute offsets."""
    if chunk_chars <= 0 or overlap_chars < 0 or overlap_chars >= chunk_chars:
        raise ValueError("chunk_chars must be positive and overlap_chars must be smaller")
    chunks: list[tuple[int, int, str]] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_chars, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        value = text[start:end].strip()
        if value:
            leading = len(text[start:end]) - len(text[start:end].lstrip())
            char_start = start + leading
            chunks.append((char_start, char_start + len(value), value))
        if end >= len(text):
            break
        start = max(end - overlap_chars, start + 1)
    return chunks


def normalized_section_spans(
    spans: list[dict[str, Any]] | None,
    *,
    source_text: str,
    source_offsets: list[int | None],
) -> list[dict[str, Any]]:
    """Project parser spans from supplied text to immutable normalized content."""
    if not spans:
        return []
    normalized: list[dict[str, Any]] = []
    for raw in spans:
        name = " ".join(str(raw.get("section_name") or raw.get("name") or "").split())
        start, end = raw.get("char_start"), raw.get("char_end")
        if not name or not isinstance(start, int) or not isinstance(end, int):
            raise ValueError("Each section span requires section_name, char_start and char_end")
        if start < 0 or end <= start or end > len(source_text):
            raise ValueError("Section span is outside supplied content")
        page_start, page_end = raw.get("page_start"), raw.get("page_end")
        if page_start is not None and (not isinstance(page_start, int) or page_start < 1):
            raise ValueError("section page_start must be a positive integer")
        if page_end is not None and (not isinstance(page_end, int) or page_end < (page_start or 1)):
            raise ValueError("section page_end must not precede page_start")
        retained = [
            index
            for index, source_offset in enumerate(source_offsets)
            if source_offset is not None and start <= source_offset < end
        ]
        if not retained:
            raise ValueError("Section span contains no text retained after normalization")
        normalized.append(
            {
                "section_name": name,
                "char_start": retained[0],
                "char_end": retained[-1] + 1,
                "page_start": page_start,
                "page_end": page_end,
            }
        )
    return sorted(normalized, key=lambda item: (item["char_start"], item["char_end"]))


def chunk_section_metadata(
    *,
    char_start: int,
    char_end: int,
    section_spans: list[dict[str, Any]],
) -> dict[str, Any]:
    """Choose the parser section with the greatest overlap, else preserve unknown."""
    overlapping = [
        (min(char_end, span["char_end"]) - max(char_start, span["char_start"]), span)
        for span in section_spans
        if span["char_start"] < char_end and char_start < span["char_end"]
    ]
    if not overlapping:
        return {"section_name": "unknown", "page_start": None, "page_end": None}
    _, section = max(overlapping, key=lambda item: item[0])
    return {
        "section_name": section["section_name"],
        "page_start": section["page_start"],
        "page_end": section["page_end"],
    }


class ResearchContentRepository:
    """Source-of-truth writes for public paper identity, content, policy and chunks."""

    def __init__(self, database_url: str | None = None) -> None:
        settings = get_settings()
        self.database_url = database_url or settings.product_database_url or settings.database_url
        self.chunk_chars = settings.embedding_chunk_chars
        self.chunk_overlap_chars = settings.embedding_chunk_overlap_chars
        self.initialize()

    def initialize(self) -> None:
        run_migrations(self.database_url)

    def create_workflow_job(
        self,
        *,
        project_id: str,
        requested_by: str,
        job_type: str,
        dedupe_key: str,
        input_json: dict[str, Any],
        checkpoint_thread_id: str,
        idempotency_key: str | None = None,
        max_attempts: int = 2,
    ) -> dict[str, Any]:
        if job_type not in WORKFLOW_TYPES:
            raise ValueError(f"Unsupported research job type: {job_type}")
        if not dedupe_key or not checkpoint_thread_id:
            raise ValueError("dedupe_key and checkpoint_thread_id are required")
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        if idempotency_key is not None:
            idempotency_key = idempotency_key.strip()
            if not idempotency_key:
                raise ValueError("Idempotency key must not be empty")
        input_hash = sha256(canonical_json(input_json))
        job = ResearchWorkflowJob(
            job_id=new_id("rjob"),
            project_id=project_id,
            requested_by=requested_by,
            job_type=job_type,
            dedupe_key=dedupe_key,
            input_json=input_json,
            input_hash=input_hash,
            status="queued",
            checkpoint_thread_id=checkpoint_thread_id,
            idempotency_key=idempotency_key,
            max_attempts=max_attempts,
        )
        with session_scope(self.database_url) as session:
            if idempotency_key is not None:
                # The unique partial index is the final safety net.  This
                # transaction lock lets a retry return the original job rather
                # than exposing an integrity error when requests race.
                session.execute(
                    text("SELECT pg_advisory_xact_lock(hashtext(:scope))"),
                    {"scope": f"{project_id}:{idempotency_key}"},
                ).scalar_one()
                existing = session.execute(
                    select(ResearchWorkflowJob).where(
                        ResearchWorkflowJob.project_id == project_id,
                        ResearchWorkflowJob.idempotency_key == idempotency_key,
                    )
                ).scalar_one_or_none()
                if existing is not None:
                    if existing.job_type != job_type or existing.input_hash != input_hash:
                        raise ValueError("Idempotency key was already used for a different request")
                    return self._job_row(existing)
            if checkpoint_thread_id is not None:
                session.execute(
                    text("SELECT pg_advisory_xact_lock(hashtext(:scope))"),
                    {"scope": f"checkpoint:{checkpoint_thread_id}"},
                ).scalar_one()
                existing_thread = session.execute(
                    select(ResearchWorkflowJob).where(
                        ResearchWorkflowJob.checkpoint_thread_id == checkpoint_thread_id,
                    )
                ).scalar_one_or_none()
                if existing_thread is not None:
                    if (
                        existing_thread.project_id != project_id
                        or existing_thread.job_type != job_type
                        or existing_thread.input_hash != input_hash
                    ):
                        raise ValueError(
                            f"Checkpoint thread ID '{checkpoint_thread_id}' was already used for a different request "
                            f"(existing: project={existing_thread.project_id}, job_type={existing_thread.job_type}, "
                            f"input_hash={existing_thread.input_hash}; requested: project={project_id}, "
                            f"job_type={job_type}, input_hash={input_hash})"
                        )
                    return self._job_row(existing_thread)

            session.add(job)
            session.flush()
            return self._job_row(job)

    def persist_public_content(
        self,
        *,
        project_id: str,
        actor_id: str,
        paper: dict[str, Any],
        text: str,
        source_url: str,
        source_type: str,
        content_scope: str = "full_text",
        policy_scope: str = "project",
        license_metadata: dict[str, Any] | None = None,
        parser_name: str | None = None,
        parser_version: str | None = None,
        section_spans: list[dict[str, Any]] | None = None,
        chunker_version: str = "research_chunks_v1",
        discovered_via: str = "direct_import",
        first_seen_in_job: str | None = None,
    ) -> dict[str, Any]:
        """Persist content before vector indexing and return its stable identifiers.

        The operation is idempotent for a paper/content hash pair.  It never
        mutates finalized text; a changed source creates a new content artifact.
        """
        if content_scope not in CONTENT_SCOPES or source_type not in SOURCE_TYPES:
            raise ValueError("Unsupported content scope or source type")
        if policy_scope not in POLICY_SCOPES or policy_scope == "shared":
            raise ValueError("Initial content policy must be private or project")
        normalized, source_offsets = normalize_text_with_source_offsets(text)
        if not normalized:
            raise ValueError("Resolved content is empty after normalization")
        paper_id = str(paper.get("paper_id") or "").strip()
        title = str(paper.get("title") or "").strip()
        if not paper_id or not title:
            raise ValueError("paper_id and title are required for durable content")
        metadata = dict(paper)
        spans = normalized_section_spans(
            section_spans,
            source_text=text,
            source_offsets=source_offsets,
        )
        content_digest = sha256(normalized)
        now = datetime.now(UTC)
        license_metadata = license_metadata or {key: paper[key] for key in ("license", "source") if paper.get(key)}
        with session_scope(self.database_url) as session:
            self._upsert_paper(session, paper, metadata, now)
            annotation = session.get(ResearchPaperProjectAnnotation, {"paper_id": paper_id, "project_id": project_id})
            if annotation is None:
                session.add(
                    ResearchPaperProjectAnnotation(
                        paper_id=paper_id,
                        project_id=project_id,
                        discovered_via=discovered_via,
                        first_seen_in_job=first_seen_in_job,
                        private_notes_json={},
                    )
                )
            content = session.execute(
                select(ScientificPaperContent).where(
                    ScientificPaperContent.paper_id == paper_id,
                    ScientificPaperContent.content_scope == content_scope,
                    ScientificPaperContent.content_hash == content_digest,
                )
            ).scalar_one_or_none()
            content_created = content is None
            if content_created:
                content = ScientificPaperContent(
                    content_id=new_id("cnt"),
                    paper_id=paper_id,
                    origin_project_id=project_id,
                    content_scope=content_scope,
                    source_url=source_url,
                    source_type=source_type,
                    normalized_text=normalized,
                    content_hash=content_digest,
                    license_metadata_json=license_metadata,
                    parser_name=parser_name,
                    parser_version=parser_version,
                    fetched_at=now,
                    created_by=actor_id,
                )
                session.add(content)
                session.flush()
                for index, (char_start, char_end, value) in enumerate(
                    chunk_text(normalized, chunk_chars=self.chunk_chars, overlap_chars=self.chunk_overlap_chars)
                ):
                    section = chunk_section_metadata(
                        char_start=char_start,
                        char_end=char_end,
                        section_spans=spans,
                    )
                    session.add(
                        ScientificPaperChunk(
                            chunk_id=new_id("chk"),
                            content_id=content.content_id,
                            paper_id=paper_id,
                            section_name=section["section_name"],
                            page_start=section["page_start"],
                            page_end=section["page_end"],
                            char_start=char_start,
                            char_end=char_end,
                            chunk_index=index,
                            chunk_text=value,
                            chunk_hash=sha256(value),
                            chunker_version=chunker_version,
                        )
                    )
            policy = session.execute(
                select(ScientificContentPolicy).where(
                    ScientificContentPolicy.content_id == content.content_id,
                    ScientificContentPolicy.owner_project_id == project_id,
                    ScientificContentPolicy.knowledge_scope == policy_scope,
                    ScientificContentPolicy.status == "active",
                )
            ).scalar_one_or_none()
            if policy is None:
                snapshot = {
                    "knowledge_scope": policy_scope,
                    "owner_project_id": project_id,
                    "license_metadata": license_metadata,
                    "content_hash": content.content_hash,
                }
                policy = ScientificContentPolicy(
                    content_policy_id=new_id("cpol"),
                    content_id=content.content_id,
                    owner_project_id=project_id,
                    knowledge_scope=policy_scope,
                    status="active",
                    sharing_policy_hash=sha256(canonical_json(snapshot)),
                    policy_snapshot_json=snapshot,
                    created_by=actor_id,
                )
                session.add(policy)
            session.flush()
            chunks = (
                session.execute(
                    select(ScientificPaperChunk.chunk_id).where(ScientificPaperChunk.content_id == content.content_id)
                )
                .scalars()
                .all()
            )
            return {
                "paper_id": paper_id,
                "content_id": content.content_id,
                "content_policy_id": policy.content_policy_id,
                "content_hash": content.content_hash,
                "chunk_ids": list(chunks),
                "created": content_created,
            }

    def persist_bibliographic_paper(
        self,
        *,
        project_id: str,
        paper: dict[str, Any],
        discovered_via: str,
        first_seen_in_job: str | None = None,
    ) -> dict[str, Any]:
        """Persist validated public identity even when abstract text is unavailable."""
        if discovered_via not in {"openalex_search", "shared_library", "direct_import", "bootstrap_import"}:
            raise ValueError("Unsupported paper discovery source")
        paper_id = str(paper.get("paper_id") or "").strip()
        title = str(paper.get("title") or "").strip()
        if not paper_id or not title:
            raise ValueError("paper_id and title are required")
        now = datetime.now(UTC)
        with session_scope(self.database_url) as session:
            self._upsert_paper(session, paper, dict(paper), now)
            annotation = session.get(ResearchPaperProjectAnnotation, {"paper_id": paper_id, "project_id": project_id})
            if annotation is None:
                session.add(
                    ResearchPaperProjectAnnotation(
                        paper_id=paper_id,
                        project_id=project_id,
                        discovered_via=discovered_via,
                        first_seen_in_job=first_seen_in_job,
                        private_notes_json={},
                    )
                )
            return {"paper_id": paper_id}

    def active_project_content_chunks(self, *, project_id: str, content_id: str) -> list[dict[str, Any]]:
        """Return chunks only when the project has an active policy for them."""
        with session_scope(self.database_url) as session:
            rows = (
                session.execute(
                    select(
                        ScientificPaperChunk.chunk_id,
                        ScientificPaperChunk.chunk_index,
                        ScientificPaperChunk.chunk_text,
                        ScientificPaperChunk.chunk_hash,
                        ScientificPaperChunk.section_name,
                        ScientificPaperChunk.page_start,
                        ScientificPaperChunk.page_end,
                        ScientificPaperContent.content_id,
                        ScientificPaperContent.content_hash,
                        ScientificPaperContent.content_scope,
                        ScientificPaper.paper_id,
                        ScientificPaper.title,
                        ScientificPaper.publication_year,
                        ScientificPaper.doi_normalized,
                        ScientificPaper.source_url,
                        ScientificContentPolicy.content_policy_id,
                    )
                    .select_from(ScientificPaperChunk)
                    .join(ScientificPaperContent, ScientificPaperContent.content_id == ScientificPaperChunk.content_id)
                    .join(ScientificPaper, ScientificPaper.paper_id == ScientificPaperChunk.paper_id)
                    .join(
                        ScientificContentPolicy, ScientificContentPolicy.content_id == ScientificPaperContent.content_id
                    )
                    .where(
                        ScientificPaperContent.content_id == content_id,
                        ScientificContentPolicy.owner_project_id == project_id,
                        ScientificContentPolicy.status == "active",
                        ScientificContentPolicy.knowledge_scope.in_(("private", "project")),
                    )
                    .order_by(ScientificPaperChunk.chunk_index)
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def list_all_project_content(self, *, project_id: str) -> list[dict[str, Any]]:
        """Return all active project-owned content records for corpus accumulation."""
        with session_scope(self.database_url) as session:
            rows = (
                session.execute(
                    select(
                        ScientificPaperContent.paper_id,
                        ScientificPaperContent.content_id,
                        ScientificPaperContent.content_hash,
                        ScientificPaperContent.content_scope,
                        ScientificContentPolicy.content_policy_id,
                    )
                    .join(
                        ScientificContentPolicy,
                        ScientificContentPolicy.content_id == ScientificPaperContent.content_id,
                    )
                    .where(
                        ScientificContentPolicy.owner_project_id == project_id,
                        ScientificContentPolicy.status == "active",
                        ScientificContentPolicy.knowledge_scope.in_(("private", "project")),
                    )
                    .order_by(ScientificPaperContent.paper_id, ScientificPaperContent.content_id)
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def embedding_rebuild_targets(self) -> dict[str, list[dict[str, Any]]]:
        """G1.4 — every queryable index target for offline vector rebuilds.

        Vector indexes are derived data: this lists the (project, corpus) and
        shared-graph groups whose stored chunks can re-seed Qdrant without any
        paper refetch.
        """
        from src.db.shared_models import SharedScientificGraphVersion

        with session_scope(self.database_url) as session:
            corpus_rows = (
                session.execute(
                    select(
                        ResearchCorpusVersion.project_id,
                        ResearchCorpusVersion.corpus_version_id,
                        func.count(ScientificPaperChunk.chunk_id).label("chunk_count"),
                    )
                    .select_from(ResearchCorpusVersion)
                    .join(
                        ResearchCorpusPaper,
                        ResearchCorpusPaper.corpus_version_id == ResearchCorpusVersion.corpus_version_id,
                    )
                    .join(ScientificPaperChunk, ScientificPaperChunk.content_id == ResearchCorpusPaper.content_id)
                    .where(
                        ResearchCorpusVersion.status == "ready",
                        ResearchCorpusVersion.queryable.is_(True),
                    )
                    .group_by(ResearchCorpusVersion.project_id, ResearchCorpusVersion.corpus_version_id)
                )
                .mappings()
                .all()
            )
            shared_ids = (
                session.execute(
                    select(SharedScientificGraphVersion.shared_graph_version_id).where(
                        SharedScientificGraphVersion.status == "published",
                        SharedScientificGraphVersion.queryable.is_(True),
                    )
                )
                .scalars()
                .all()
            )
        return {
            "corpus": [dict(row) for row in corpus_rows],
            "shared": [{"shared_graph_version_id": value} for value in shared_ids],
        }

    def corpus_chunks(self, *, project_id: str, corpus_version_id: str) -> list[dict[str, Any]]:
        """Load only active project-authorized chunks from a ready pinned corpus."""
        with session_scope(self.database_url) as session:
            corpus = session.get(ResearchCorpusVersion, corpus_version_id)
            if corpus is None or corpus.project_id != project_id or corpus.status != "ready" or not corpus.queryable:
                raise ValueError("Corpus is not a queryable project corpus")
            rows = (
                session.execute(
                    select(
                        ResearchCorpusPaper.paper_id,
                        ResearchCorpusPaper.content_id,
                        ResearchCorpusPaper.content_policy_id,
                        ScientificPaper.title,
                        ScientificPaper.publication_year,
                        ScientificPaper.doi_normalized,
                        ScientificPaper.source_url,
                        ScientificPaper.publication_status,
                        ScientificPaper.evidence_quality,
                        ScientificPaperContent.content_hash,
                        ScientificPaperContent.content_scope,
                        ScientificPaperChunk.chunk_id,
                        ScientificPaperChunk.chunk_text,
                        ScientificPaperChunk.chunk_hash,
                        ScientificPaperChunk.chunk_index,
                        ScientificPaperChunk.section_name,
                        ScientificPaperChunk.page_start,
                        ScientificPaperChunk.page_end,
                    )
                    .select_from(ResearchCorpusPaper)
                    .join(ScientificPaper, ScientificPaper.paper_id == ResearchCorpusPaper.paper_id)
                    .join(ScientificPaperContent, ScientificPaperContent.content_id == ResearchCorpusPaper.content_id)
                    .join(ScientificPaperChunk, ScientificPaperChunk.content_id == ResearchCorpusPaper.content_id)
                    .join(
                        ScientificContentPolicy,
                        ScientificContentPolicy.content_policy_id == ResearchCorpusPaper.content_policy_id,
                    )
                    .where(
                        ResearchCorpusPaper.corpus_version_id == corpus_version_id,
                        ResearchCorpusPaper.review_status == "valid",
                        ScientificContentPolicy.status == "active",
                        (ScientificContentPolicy.owner_project_id == project_id)
                        | (ScientificContentPolicy.knowledge_scope == "shared"),
                    )
                    .order_by(ResearchCorpusPaper.paper_id, ScientificPaperChunk.chunk_index)
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def shared_graph_chunks(self, *, shared_graph_version_id: str) -> list[dict[str, Any]]:
        """Load reusable evidence for one published/queryable sealed shared version."""
        from src.db.shared_models import (
            ScientificEdgePromotion,
            ScientificEdgePromotionEvidence,
            SharedGraphVersionPromotion,
            SharedScientificGraphVersion,
        )

        with session_scope(self.database_url) as session:
            version = session.get(SharedScientificGraphVersion, shared_graph_version_id)
            if version is None or version.status != "published" or not version.queryable:
                raise ValueError("Shared graph is not published and queryable")
            rows = (
                session.execute(
                    select(
                        ScientificEdgePromotion.promotion_id,
                        ScientificEdgePromotionEvidence.content_policy_id,
                        ScientificPaper.paper_id,
                        ScientificPaper.title,
                        ScientificPaper.publication_year,
                        ScientificPaper.doi_normalized,
                        ScientificPaper.source_url,
                        ScientificPaper.publication_status,
                        ScientificPaper.evidence_quality,
                        ScientificPaperContent.content_id,
                        ScientificPaperContent.content_hash,
                        ScientificPaperContent.content_scope,
                        ScientificPaperChunk.chunk_id,
                        ScientificPaperChunk.chunk_index,
                        ScientificPaperChunk.chunk_text,
                        ScientificPaperChunk.chunk_hash,
                        ScientificPaperChunk.section_name,
                        ScientificPaperChunk.page_start,
                        ScientificPaperChunk.page_end,
                    )
                    .select_from(SharedGraphVersionPromotion)
                    .join(
                        ScientificEdgePromotion,
                        ScientificEdgePromotion.promotion_id == SharedGraphVersionPromotion.promotion_id,
                    )
                    .join(
                        ScientificEdgePromotionEvidence,
                        ScientificEdgePromotionEvidence.promotion_id == ScientificEdgePromotion.promotion_id,
                    )
                    .join(
                        ScientificContentPolicy,
                        ScientificContentPolicy.content_policy_id == ScientificEdgePromotionEvidence.content_policy_id,
                    )
                    .join(
                        ScientificPaperChunk,
                        ScientificPaperChunk.chunk_id == ScientificEdgePromotionEvidence.chunk_id,
                    )
                    .join(
                        ScientificPaperContent,
                        ScientificPaperContent.content_id == ScientificPaperChunk.content_id,
                    )
                    .join(ScientificPaper, ScientificPaper.paper_id == ScientificPaperChunk.paper_id)
                    .where(
                        SharedGraphVersionPromotion.shared_graph_version_id == shared_graph_version_id,
                        ScientificEdgePromotion.status == "approved",
                        ScientificContentPolicy.status == "active",
                        ScientificContentPolicy.knowledge_scope == "shared",
                        ScientificContentPolicy.approved_for_reuse_at.is_not(None),
                    )
                    .order_by(ScientificEdgePromotion.promotion_id, ScientificPaperChunk.chunk_index)
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def set_workflow_status(
        self,
        *,
        job_id: str,
        status: str,
        result_resource_type: str | None = None,
        result_resource_id: str | None = None,
        error_code: str | None = None,
        error_detail: str | None = None,
    ) -> None:
        values: dict[str, Any] = {"status": status}
        if status == "running":
            values["started_at"] = datetime.now(UTC)
        if status in {"completed", "failed", "cancelled"}:
            values["completed_at"] = datetime.now(UTC)
        values.update(
            result_resource_type=result_resource_type,
            result_resource_id=result_resource_id,
            error_code=error_code,
            error_detail=error_detail,
        )
        with session_scope(self.database_url) as session:
            session.execute(update(ResearchWorkflowJob).where(ResearchWorkflowJob.job_id == job_id).values(**values))

    def set_workflow_progress(self, *, job_id: str, progress: dict[str, Any]) -> None:
        """Merge a progress snapshot into a durable workflow row.

        Graph builds run outside the LangGraph state, so their per-stage ledger
        needs its own home; keeping it on the job row makes a finished build
        answerable about what it dropped and why.
        """
        with session_scope(self.database_url) as session:
            job = session.get(ResearchWorkflowJob, job_id)
            if job is None:
                return
            job.progress_json = {**(job.progress_json or {}), **progress}

    def claim_queued_workflows(
        self,
        *,
        worker_id: str,
        job_types: set[str],
        limit: int = 5,
        job_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Lease queued durable workflows exactly once for a worker process.

        When *job_id* is provided only that specific job is eligible for
        claiming.  This is used by the pilot runner to claim exactly the one
        experiment job it dispatched without accidentally leasing unrelated
        experiment jobs from other projects.  Callers that omit *job_id*
        retain the original global-claim behaviour.
        """
        if not job_types or limit < 1:
            return []
        lease_until = datetime.now(UTC) + timedelta(seconds=get_settings().research_workflow_lease_seconds)
        with session_scope(self.database_url) as session:
            stmt = (
                select(ResearchWorkflowJob)
                .where(
                    ResearchWorkflowJob.status == "queued",
                    ResearchWorkflowJob.job_type.in_(job_types),
                    ResearchWorkflowJob.attempt < ResearchWorkflowJob.max_attempts,
                )
                .order_by(ResearchWorkflowJob.created_at)
                .with_for_update(skip_locked=True)
            )
            if job_id is not None:
                stmt = stmt.where(ResearchWorkflowJob.job_id == job_id)
            rows = list(session.execute(stmt.limit(limit)).scalars())
            for row in rows:
                row.status = "running"
                row.lease_owner = worker_id
                row.lease_expires_at = lease_until
                row.attempt += 1
                row.started_at = row.started_at or datetime.now(UTC)
            return [
                self._job_row(row)
                | {
                    "requested_by": row.requested_by,
                    "input_json": row.input_json,
                    "attempt": row.attempt,
                }
                for row in rows
            ]

    def fail_or_requeue_workflow(self, *, job_id: str, error_code: str, error_detail: str) -> str:
        """Record a run failure, requeuing the job if it still has attempts left.

        Mirrors requeue_expired_workflows's own attempt-vs-max_attempts check, so
        a job that raises mid-run gets the same number of tries as one whose
        lease merely expired. Without this, every service's except-handler wrote
        status="failed" unconditionally — burning a job's remaining retries on
        any exception, including transient ones — and since checkpoint_thread_id
        is a plain UNIQUE column, a fresh job for the same project+corpus
        couldn't even be created afterward. The corpus was dead until someone
        deleted the row by hand.
        """
        now = datetime.now(UTC)
        with session_scope(self.database_url) as session:
            row = session.execute(
                select(ResearchWorkflowJob).where(ResearchWorkflowJob.job_id == job_id).with_for_update()
            ).scalar_one()
            row.error_code = error_code
            row.error_detail = error_detail
            if row.attempt >= row.max_attempts:
                row.status = "failed"
                row.completed_at = now
            else:
                row.status = "queued"
                row.lease_owner = None
                row.lease_expires_at = None
            return row.status

    def requeue_expired_workflows(
        self,
        *,
        job_types: set[str],
        project_id: str | None = None,
        job_id: str | None = None,
    ) -> int:
        """Recover work after a process crash without claiming HITL rows."""
        if not job_types:
            return 0
        now = datetime.now(UTC)
        with session_scope(self.database_url) as session:
            stmt = select(ResearchWorkflowJob).where(
                ResearchWorkflowJob.status == "running",
                ResearchWorkflowJob.job_type.in_(job_types),
                ResearchWorkflowJob.lease_expires_at.is_not(None),
                ResearchWorkflowJob.lease_expires_at < now,
            )
            if project_id is not None:
                stmt = stmt.where(ResearchWorkflowJob.project_id == project_id)
            if job_id is not None:
                stmt = stmt.where(ResearchWorkflowJob.job_id == job_id)
            expired = list(session.execute(stmt.with_for_update(skip_locked=True)).scalars())
            for row in expired:
                if row.attempt >= row.max_attempts:
                    row.status = "failed"
                    row.error_code = "LEASE_EXPIRED"
                    row.error_detail = "Worker lease expired after maximum attempts"
                    row.completed_at = now
                else:
                    row.status = "queued"
                    row.lease_owner = None
                    row.lease_expires_at = None
            return len(expired)

    def workflow_job(self, *, project_id: str, job_id: str) -> dict[str, Any] | None:
        with session_scope(self.database_url) as session:
            row = (
                session.execute(
                    select(ResearchWorkflowJob.__table__).where(
                        ResearchWorkflowJob.project_id == project_id, ResearchWorkflowJob.job_id == job_id
                    )
                )
                .mappings()
                .one_or_none()
            )
        return dict(row) if row else None

    def import_exploratory_report(
        self,
        *,
        project_id: str,
        actor_id: str,
        report_version_id: str,
        report: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute import exploratory report."""
        papers = [paper for paper in report.get("papers", []) if paper.get("review_status", "valid") == "valid"]
        if not papers:
            raise ValueError("The report has no validated papers to import")
        job = self.create_workflow_job(
            project_id=project_id,
            requested_by=actor_id,
            job_type="corpus_import",
            dedupe_key=report_version_id,
            input_json={"report_version_id": report_version_id},
            checkpoint_thread_id=f"corpus-import:{report_version_id}",
        )
        members: list[dict[str, str]] = []
        for paper in papers:
            abstract = str(paper.get("abstract") or "").strip()
            if not abstract:
                continue
            saved = self.persist_public_content(
                project_id=project_id,
                actor_id=actor_id,
                paper=paper,
                text=abstract,
                source_url=str(paper.get("url") or ""),
                source_type="openalex_abstract",
                content_scope="abstract",
                discovered_via="bootstrap_import",
                first_seen_in_job=job["job_id"],
            )
            members.append(saved)
        if not members:
            raise ValueError("Validated papers have no importable abstracts")
        corpus_hash = sha256(
            canonical_json(
                sorted(
                    [
                        {key: member[key] for key in ("paper_id", "content_id", "content_policy_id", "content_hash")}
                        for member in members
                    ],
                    key=lambda item: item["paper_id"],
                )
            )
        )
        with session_scope(self.database_url) as session:
            session.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:scope))"),
                {"scope": f"corpus_seal:{project_id}:{corpus_hash}"},
            ).scalar_one()

            existing = session.execute(
                select(ResearchCorpusVersion).where(
                    ResearchCorpusVersion.project_id == project_id,
                    ResearchCorpusVersion.corpus_hash == corpus_hash,
                )
            ).scalar_one_or_none()

            if existing is not None:
                workflow = session.get(ResearchWorkflowJob, job["job_id"])
                if workflow is not None:
                    workflow.status = "completed"
                    workflow.result_resource_type = "corpus_version"
                    workflow.result_resource_id = existing.corpus_version_id
                    workflow.completed_at = datetime.now(UTC)
                return {
                    "corpus_version_id": existing.corpus_version_id,
                    "corpus_hash": corpus_hash,
                    "included_count": existing.included_count,
                    "status": existing.status,
                }

            session.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:scope))"),
                {"scope": f"corpus_version:{project_id}"},
            ).scalar_one()

            number = session.execute(
                select(func.coalesce(func.max(ResearchCorpusVersion.version_number), 0) + 1).where(
                    ResearchCorpusVersion.project_id == project_id
                )
            ).scalar_one()
            corpus = ResearchCorpusVersion(
                corpus_version_id=new_id("corpus"),
                project_id=project_id,
                source_report_version_id=report_version_id,
                version_number=number,
                origin="exploratory_import",
                content_scope="abstract",
                status="building",
                included_count=len(members),
                flow_counts_json={"validated_report_papers": len(members)},
                created_by_job_id=job["job_id"],
                created_by=actor_id,
            )
            session.add(corpus)
            session.flush()
            for member in members:
                session.add(
                    ResearchCorpusPaper(
                        corpus_version_id=corpus.corpus_version_id,
                        paper_id=member["paper_id"],
                        content_id=member["content_id"],
                        content_policy_id=member["content_policy_id"],
                        review_status="valid",
                        content_scope="abstract",
                        content_hash=member["content_hash"],
                    )
                )
            session.flush()
            corpus.corpus_hash, corpus.status, corpus.queryable = corpus_hash, "ready", True
            workflow = session.get(ResearchWorkflowJob, job["job_id"])
            if workflow is not None:
                workflow.status = "completed"
                workflow.result_resource_type = "corpus_version"
                workflow.result_resource_id = corpus.corpus_version_id
                workflow.completed_at = datetime.now(UTC)
            return {
                "corpus_version_id": corpus.corpus_version_id,
                "corpus_hash": corpus_hash,
                "included_count": len(members),
                "status": "ready",
            }

    @staticmethod
    def _job_row(job: ResearchWorkflowJob) -> dict[str, Any]:
        return {
            "job_id": job.job_id,
            "project_id": job.project_id,
            "job_type": job.job_type,
            "status": job.status,
            "checkpoint_thread_id": job.checkpoint_thread_id,
            "input_hash": job.input_hash,
        }

    @staticmethod
    def _upsert_paper(session: Any, paper: dict[str, Any], metadata: dict[str, Any], now: datetime) -> None:
        paper_id = str(paper["paper_id"])
        authors = paper.get("authors") or []
        publication_year = paper.get("year")
        if publication_year is not None:
            publication_year = int(publication_year)
        doi = paper.get("doi")
        publication_status = str(paper.get("publication_status") or "unknown")
        evidence_quality = str(paper.get("evidence_quality") or "normal")
        if publication_status not in {"published", "preprint", "retracted", "unknown"}:
            raise ValueError("Unsupported publication_status")
        if evidence_quality not in {"normal", "caution", "blocked"}:
            raise ValueError("Unsupported evidence_quality")
        stmt = (
            pg_insert(ScientificPaper)
            .values(
                paper_id=paper_id,
                openalex_id=paper.get("openalex_id") or (paper_id if paper_id.startswith("W") else None),
                doi_normalized=str(doi).strip().lower() if doi else None,
                title=str(paper["title"]).strip(),
                title_normalized=normalized_title(str(paper["title"])),
                abstract=paper.get("abstract"),
                abstract_hash=sha256(str(paper["abstract"])) if paper.get("abstract") else None,
                authors_json=authors,
                publication_year=publication_year,
                language=paper.get("language"),
                source_url=str(paper.get("url") or paper.get("source_url") or ""),
                source_name=str(paper.get("source_name") or "openalex"),
                is_open_access=bool(paper.get("is_open_access", False)),
                publication_status=publication_status,
                evidence_quality=evidence_quality,
                metadata_json=metadata,
                metadata_hash=sha256(canonical_json(metadata)),
                first_seen_at=now,
                updated_at=now,
            )
            .on_conflict_do_update(
                index_elements=[ScientificPaper.paper_id],
                set_={
                    "openalex_id": pg_insert(ScientificPaper).excluded.openalex_id,
                    "doi_normalized": pg_insert(ScientificPaper).excluded.doi_normalized,
                    "title": pg_insert(ScientificPaper).excluded.title,
                    "title_normalized": pg_insert(ScientificPaper).excluded.title_normalized,
                    "abstract": pg_insert(ScientificPaper).excluded.abstract,
                    "abstract_hash": pg_insert(ScientificPaper).excluded.abstract_hash,
                    "authors_json": pg_insert(ScientificPaper).excluded.authors_json,
                    "publication_year": pg_insert(ScientificPaper).excluded.publication_year,
                    "language": pg_insert(ScientificPaper).excluded.language,
                    "source_url": pg_insert(ScientificPaper).excluded.source_url,
                    "source_name": pg_insert(ScientificPaper).excluded.source_name,
                    "is_open_access": pg_insert(ScientificPaper).excluded.is_open_access,
                    "publication_status": pg_insert(ScientificPaper).excluded.publication_status,
                    "evidence_quality": pg_insert(ScientificPaper).excluded.evidence_quality,
                    "metadata_json": pg_insert(ScientificPaper).excluded.metadata_json,
                    "metadata_hash": pg_insert(ScientificPaper).excluded.metadata_hash,
                    "updated_at": pg_insert(ScientificPaper).excluded.updated_at,
                },
            )
        )
        session.execute(stmt)
