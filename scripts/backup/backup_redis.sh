#!/bin/sh
# Take one consistent snapshot of Redis and check it (FL-87).
#
#   REDIS_URL=redis://redis:6379/0 BACKUP_DIR=/backups scripts/backup/backup_redis.sh [NAME]
#
# Runs in the redis image (the `backup` service of docker-compose.yml, once a day) or
# anywhere with redis-cli and redis-check-rdb. `redis-cli --rdb` asks the server for a
# replication snapshot, so the file is one moment in time and holds everything: online
# features, labels, cases, the audit trail.
#
# Without NAME it writes fraudlens-<weekday>.rdb, so there are always the last seven days
# and never more. A day's file is replaced only by a snapshot that passed its check. With
# NAME (make backup uses the time) it writes fraudlens-NAME.rdb, which nothing replaces.
set -eu

url=${REDIS_URL:?set REDIS_URL}
dir=${BACKUP_DIR:?set BACKUP_DIR}
name=${1:-$(date -u +%a | tr '[:upper:]' '[:lower:]')}
partial="$dir/.partial.rdb"

mkdir -p "$dir"
redis-cli -u "$url" --rdb "$partial" > /dev/null
if ! report=$(redis-check-rdb "$partial" 2>&1); then
  echo "$report" >&2
  echo "the snapshot failed its check; the earlier backups are untouched" >&2
  exit 1
fi
mv "$partial" "$dir/fraudlens-$name.rdb"
echo "backup $dir/fraudlens-$name.rdb ($(wc -c < "$dir/fraudlens-$name.rdb") bytes)"
