#!/usr/bin/env bash
# Prove that a backup can be restored (FL-87): make backup-check, and a CI job.
#
# Uses two Compose projects of its own, without the API, so there is no image to build and
# your own data is not touched. The first writes data and lets the backup service take its
# first snapshot. The second stands for a new machine: the snapshot is restored into it and
# compared, also after a restart. A damaged file must change nothing.
set -euo pipefail

cd "$(dirname "$0")/../.."
run_id=$(date -u +%s)
export BACKUPS=${TMPDIR:-/tmp}/fl-backup-check-$run_id
mkdir -p "$BACKUPS"

project() { export COMPOSE_PROJECT_NAME="fl-backup-$1-$run_id"; }
cli() { docker compose exec -T redis redis-cli "$@" | tr -d '\r'; }
fail() { echo "::error::$1" >&2; exit 1; }

project old
docker compose up -d --wait redis
cli set fraudlens:v2:case:1 '{"status": "open"}' > /dev/null
cli zadd fraudlens:v2:cases 1 1 > /dev/null
cli xadd fraudlens:v2:audit '*' v label > /dev/null
cli set fraudlens:v2:expiring x ex 5000 > /dev/null
docker compose up -d backup
for _ in $(seq 60); do
  backup=$(find "$BACKUPS" -name 'fraudlens-*.rdb')
  [ -n "$backup" ] && break
  sleep 0.5
done
[ -n "$backup" ] || { docker compose logs backup; fail "the backup service made no backup"; }
docker compose exec -T backup sh /backup_redis.sh > /dev/null
docker compose exec -T backup sh /backup_redis.sh by-hand > /dev/null
[ "$(find "$BACKUPS" -name 'fraudlens-*.rdb' | wc -l)" -le 3 ] || fail "a day has more than one file"
[ -f "$BACKUPS/fraudlens-by-hand.rdb" ] || fail "a named backup is missing"
docker compose stop

project new
docker compose up -d --wait redis
cli set written-before-the-restore 1 > /dev/null
echo "not a snapshot" > "$BACKUPS/broken.rdb"
if scripts/backup/restore_redis.sh "$BACKUPS/broken.rdb"; then fail "a damaged file was accepted"; fi
[ "$(cli dbsize)" = 1 ] || fail "a refused restore changed the data"

scripts/backup/restore_redis.sh "$backup"
for round in restored restarted; do
  [ "$(cli dbsize)" = 4 ] || fail "$round: expected the 4 keys of the backup, got $(cli dbsize)"
  [ "$(cli get fraudlens:v2:case:1)" = '{"status": "open"}' ] || fail "$round: the case is missing"
  [ "$(cli xlen fraudlens:v2:audit)" = 1 ] || fail "$round: the audit trail is missing"
  [ "$(cli ttl fraudlens:v2:expiring)" -gt 4000 ] || fail "$round: the expiry was lost"
  docker compose restart redis > /dev/null
  docker compose up -d --wait redis
done
docker compose exec -T redis sh -c 'ls -d /data/before-restore-*' > /dev/null || fail "the earlier data was not kept"
docker compose stop

echo "backup, restore into a new Redis, restart and refusal of a damaged file all work"
echo "left over: Compose projects fl-backup-old-$run_id and fl-backup-new-$run_id, and $BACKUPS"
