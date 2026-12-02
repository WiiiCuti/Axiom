#!/usr/bin/env python
"""G1.2 — backfill licence metadata into the paper registry.

Every stored paper carries a normalized DOI, and OpenAlex resolves a DOI to
the licence of its best OA location. Finalized content rows are immutable by
trigger, so the healable home for licence metadata is the paper registry
(``scientific_papers.metadata_json``); content rows receive their licence at
ingest time only. Papers whose provider supplies no licence keep an explicit
``"license": null`` so "unknown" stays distinguishable from "never checked".

Usage:
    .venv/bin/python scripts/backfill_licenses.py [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import re
import sys

import httpx

# arXiv DOIs sometimes carry a version suffix ("...2504.10916v2") that
# OpenAlex does not index; the unversioned DOI resolves to the same work.
_ARXIV_VERSION_RE = re.compile(r"(10\.48550/arxiv\.\d{4}\.\d{4,5})v\d+$", re.IGNORECASE)


def _normalize_doi(doi: str) -> str:
    doi = doi.strip().lower()
    return _ARXIV_VERSION_RE.sub(r"\1", doi)


def rows_missing_license(db: dict) -> list[tuple[str, str]]:
    """(paper_id, doi) for papers whose registry metadata lacks a licence."""
    with db["conn"].cursor() as cur:
        cur.execute(
            """
            select p.paper_id, p.doi_normalized
            from scientific_papers p
            where coalesce(p.doi_normalized, '') != ''
              and coalesce(p.metadata_json->>'license', '') in ('', 'null')
            """
        )
        return [(r[0], r[1]) for r in cur.fetchall()]


def fetch_licenses(dois: list[str]) -> dict[str, dict]:
    """doi -> licence metadata via per-DOI OpenAlex lookup.

    This OpenAlex deployment rejects OR-ed DOI filters (``doi:a|doi:b`` is a
    400), so resolve one DOI per request; ~80 sequential calls is fine for a
    one-off heal.
    """
    out: dict[str, dict] = {}
    with httpx.Client(timeout=60) as client:
        for doi in sorted({_normalize_doi(d) for d in dois}):
            try:
                resp = client.get(
                    "https://api.openalex.org/works",
                    params={"filter": f"doi:{doi}", "per-page": 1},
                )
            except httpx.HTTPError:
                continue
            if resp.status_code != 200:
                continue
            for work in resp.json().get("results", []):
                best_oa = work.get("best_oa_location") or {}
                primary = work.get("primary_location") or {}
                licence = best_oa.get("license") or primary.get("license")
                oa_status = (work.get("open_access") or {}).get("oa_status")
                out[doi] = {"license": licence, "oa_status": oa_status, "source": "openalex"}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    import psycopg

    with psycopg.connect("postgresql://postgres:postgres@localhost:15432/axiom") as conn:
        rows = rows_missing_license({"conn": conn})
        print(f"papers without licence metadata: {len(rows)}")
        by_doi = fetch_licenses([doi for _, doi in rows])
        updated = 0
        with conn.cursor() as cur:
            for paper_id, doi in rows:
                meta = by_doi.get(_normalize_doi(doi)) or {"license": None, "source": "openalex"}
                if args.dry_run:
                    print(f"  would set {paper_id} <- {meta}")
                else:
                    cur.execute(
                        "update scientific_papers set metadata_json = coalesce(metadata_json, '{}'::jsonb) || %s::jsonb, "
                        "updated_at = now() where paper_id = %s",
                        (json.dumps(meta), paper_id),
                    )
                updated += 1
        if not args.dry_run:
            conn.commit()
        resolved = sum(1 for _, doi in rows if by_doi.get(_normalize_doi(doi)))
        with_licence = sum(1 for _, doi in rows if (by_doi.get(_normalize_doi(doi)) or {}).get("license"))
        mode = "dry-run, no rows written" if args.dry_run else f"updated {updated} rows"
        print(f"{mode}; OpenAlex matched {resolved}/{len(rows)}, licence value found {with_licence}/{len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
