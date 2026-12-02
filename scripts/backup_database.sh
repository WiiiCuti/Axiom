#!/usr/bin/env bash
# G1.1 — nightly-style backup for the research store (plan: RESEARCH_PROCESS_
# IMPROVEMENT_PLAN.md). Dumps the dockerized Postgres to ./backups, keeps the
# newest KEEP backups. Restore sanity-check:
#   gunzip -c backups/<file>.sql.gz | docker exec -i axiom-postgres-1 \
#     psql -U postgres -d axiom_restore   # into a scratch DB, then diff
set -euo pipefail

cd "$(dirname "$0")/.."
CONTAINER="${POSTGRES_CONTAINER:-axiom-postgres-1}"
KEEP="${KEEP_BACKUPS:-7}"
mkdir -p backups

STAMP="$(date -u +%Y%m%d-%H%M%S)"
OUT="backups/axiom-${STAMP}.sql.gz"
docker exec "${CONTAINER}" pg_dump -U postgres -d axiom | gzip > "${OUT}"
echo "backup written: ${OUT} ($(du -h "${OUT}" | cut -f1))"

# Rotate: keep the newest $KEEP backups.
ls -1t backups/axiom-*.sql.gz | tail -n +$((KEEP + 1)) | xargs -r rm --
echo "kept $(ls -1 backups/axiom-*.sql.gz | wc -l) backup(s) (KEEP=${KEEP})"
