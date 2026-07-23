# AGENTS.md

Goal: sync Pi coding-agent session JSONL files into MLflow traces.

This project runs as a Docker service that:
- watches `/Users/nguyenhuynh/.pi/agent/sessions` mounted as `/pi-sessions`
- reads Pi `*.jsonl` session files
- converts session, turn, message, and tool events into MLflow spans
- sends traces to `MLFLOW_TRACKING_URI`
- stores sync state in `./state/synced.json`

Key behavior:
- Do not resync every file on every poll.
- Use `size`, `mtime`, and content hash to detect changed sessions.
- Skip recently modified files using `STABLE_SECONDS` to avoid syncing active sessions.
- Sync only new or changed JSONL files.
- Keep the Pi session mount read-only.

Important files:
- `sync_pi_sessions.py` — main sync worker
- `docker-compose.yml` — local service definition
- `Dockerfile` — container image
- `state/` — persisted sync state, do not delete unless forcing full resync

Run:

```bash
docker compose up -d --build
```

Logs:

```bash
docker logs -f pi-mlflow-sync
```

MLflow should be reachable from Docker, usually:

```bash
MLFLOW_TRACKING_URI=http://host.docker.internal:5000
```
