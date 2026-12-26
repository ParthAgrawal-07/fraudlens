# ADR 0031 · Daily Redis snapshots, restored in CI

## Context

Redis is the only store: the online features, the labels, the analysts' cases and the audit
trail live nowhere else. The append-only file in `docker-compose.yml` survives a restart,
but not a lost disk, a mistaken `FLUSHALL` or a bad write, which it records faithfully.

## Decision

- **A `backup` service in Docker Compose** takes a snapshot at start and then once a day
  with `redis-cli --rdb`. That is the replication snapshot, so a file is one moment in time
  even while payments are scored.
- **One file per weekday** in `backups/` on the host: always the last seven days, never
  more, and nothing to prune. A file replaces last week's only after `redis-check-rdb`
  accepted it. `make backup` writes a file with the time in its name, which nothing
  replaces.
- **`make restore BACKUP=...`** checks the file, stops the API, moves the current data
  aside inside the volume, loads the snapshot and rebuilds the append-only file from it.
- **CI restores a backup** (`make backup-check`): written by one Compose project, restored
  into a new one, compared key by key, and again after a restart. A backup nobody has
  restored is a guess.
- `backups/` is ignored by git, because snapshots hold customers' history.

## Alternatives

- **Exporting keys to JSON** would survive a change of Redis version, but reads keys one by
  one, so a payment scored halfway through leaves an inconsistent copy.
- **Uploading to object storage** protects against losing the machine. It needs an account,
  a bucket and a key; until there is one, copy `backups/` elsewhere.

## Consequences

At most a day of data is lost on restore, less with `make backup` before a risky change.
The live demo is not covered: Render's free Key Value is in memory only and accepts no
connections from outside its workspace. Backing it up needs a paid Key Value with
persistence, or a paid cron job there that runs `backup_redis.sh` and has somewhere to put
the files.
