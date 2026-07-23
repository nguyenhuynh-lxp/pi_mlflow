FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY sync_pi_sessions.py .

ENV PI_SESSION_DIR=/pi-sessions
ENV MLFLOW_TRACKING_URI=http://host.docker.internal:5000
ENV MLFLOW_EXPERIMENT=pi-coding-agent
ENV STATE_FILE=/state/synced.json
ENV POLL_SECONDS=30
ENV STABLE_SECONDS=60

CMD ["python", "sync_pi_sessions.py"]
