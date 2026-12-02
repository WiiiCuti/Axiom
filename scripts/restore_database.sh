#!/usr/bin/env bash
# G1.1 — restore a backup produced by scripts/backup_database.sh.
#
# Restores into a scratch database by default so a bad dump can never take
# down the live store; pass --target to overwrite a specific (existing)
# database. Acceptance from the plan: dump -> restore into an empty DB ->
# the app suite runs against it.
#
# Usage:
#   scripts/restore_database.sh backups/axiom-20260822-143122.sql.gz
#   scripts/restore_database.sh <dump> --target axiom   # overwrite live
set -euo pipefail

CONTAINER="${POSTGRES_CONTAINER:-axiom-postgres-1}"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <backup.sql.gz> [--target <db>] [--drop]" >&2
  exit 1
fi

DUMP="$1"; shift
TARGET="axiom_restore"
DROP=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) TARGET="$2"; shift 2 ;;
    --drop) DROP=true; shift ;;
    *) echo "unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ ! -f "$DUMP" ]]; then
  echo "dump not found: $DUMP" >&2
  exit 1
fi

if $DROP; then
  echo "dropping database ${TARGET}..."
  docker exec "${CONTAINER}" psql -U postgres -d postgres -c \
    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = '${TARGET}' AND pid <> pg_backend_pid();" >/dev/null
  docker exec "${CONTAINER}" psql -U postgres -d postgres -c "DROP DATABASE IF EXISTS ${TARGET};" >/dev/null
fi

echo "creating database ${TARGET} (if missing)..."
docker exec "${CONTAINER}" psql -U postgres -d postgres -tc \
  "SELECT 1 FROM pg_database WHERE datname = '${TARGET}'" | grep -q 1 \
  || docker exec "${CONTAINER}" psql -U postgres -d postgres -c "CREATE DATABASE ${TARGET};" >/dev/null

echo "restoring ${DUMP} into ${TARGET}..."
gunzip -c "$DUMP" | docker exec -i "${CONTAINER}" psql -U postgres -d "${TARGET}" -q \
  2> >(grep -v "^$" >&2)

TABLES="$(docker exec "${CONTAINER}" psql -U postgres -d "${TARGET}" -tAc \
  "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'public'")"
ROWS="$(docker exec "${CONTAINER}" psql -U postgres -d "${TARGET}" -tAc \
  "SELECT COALESCE(sum(n_live_tup), 0) FROM pg_stat_user_tables")"
echo "restore complete: ${TARGET} has ${TABLES} tables (~${ROWS} rows estimated)."
echo "Sanity check: point DATABASE_URL at ${TARGET} and run the test suite."
