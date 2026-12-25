#!/usr/bin/env bash
# Put a backup back into the Redis of docker-compose.yml (FL-87).
#
#   make restore BACKUP=backups/fraudlens-fri.rdb
#
# Stops the API, swaps the data and starts both again. What was there before is moved to a
# before-restore-<time> folder in the redis-data volume, never deleted. The append-only
# file is rebuilt from the snapshot: Redis would otherwise start from the old one.
set -euo pipefail

file=${1:?usage: restore_redis.sh BACKUP_FILE}
[ -f "$file" ] || { echo "no such file: $file" >&2; exit 2; }
file=$(cd "$(dirname "$file")" && pwd)/$(basename "$file")
in_redis_image=(docker compose run --rm --no-deps -T -v "$file:/restore.rdb:ro")

if ! "${in_redis_image[@]}" --entrypoint redis-check-rdb redis /restore.rdb > /dev/null; then
  echo "$file is not a valid Redis snapshot; nothing was changed" >&2
  exit 1
fi

running=$(docker compose ps --services --status running)
docker compose stop api backup redis
"${in_redis_image[@]}" --entrypoint sh redis -euc '
  aside=/data/before-restore-$(date -u +%Y%m%dT%H%M%SZ)
  mkdir "$aside"
  for old in /data/dump.rdb /data/appendonlydir; do
    if [ -e "$old" ]; then mv "$old" "$aside/"; fi
  done
  cp /restore.rdb /data/dump.rdb
  redis-server --dir /data --appendonly no --save "" --daemonize yes > /dev/null
  until redis-cli ping 2> /dev/null | grep -q PONG; do sleep 0.2; done
  redis-cli config set appendonly yes > /dev/null
  while redis-cli info persistence | grep -Eq "aof_rewrite_(in_progress|scheduled):1"; do
    sleep 0.2
  done
  echo "restored $(redis-cli dbsize) keys; the earlier data is in $aside of the volume"
  redis-cli shutdown nosave 2> /dev/null || true
  chown -R redis:redis /data
'
docker compose up -d --no-build --wait redis
for service in api backup; do
  if grep -qx "$service" <<< "$running"; then docker compose up -d --no-build "$service"; fi
done
