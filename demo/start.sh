#!/usr/bin/env bash
# Start the whole demo: 8 cameras replaying real footage, ingestion with the live viewer,
# OpenVINO INT8 inference, Prometheus, Grafana and MLflow (with the experiment history).
# Runs by itself when a GitHub Codespace starts; elsewhere: bash demo/start.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# Wait for the Docker daemon (in a Codespace it starts together with the container).
for _ in $(seq 1 60); do docker info >/dev/null 2>&1 && break; sleep 2; done

# MLflow: load the experiment history and the model registry once (6 versions, v4 @champion).
# demo/mlflow-demo-data.tgz holds runs, metrics, parameters, tags and the registry, without the model
# weight files: the live system loads its model from models/accelerated/, not from MLflow.
if ! docker volume inspect caurong-mlflow_mlflow-data >/dev/null 2>&1; then
  docker volume create caurong-mlflow_mlflow-data >/dev/null
  docker run --rm -v caurong-mlflow_mlflow-data:/m -v "$PWD/demo:/in:ro" alpine \
    sh -c "cd /m && tar xzf /in/mlflow-demo-data.tgz"
  echo "MLflow history restored."
fi
docker compose -f docker-compose.mlflow.yml up -d

# In a Codespace the services are reached at https://<codespace>-<port>.<domain>, not localhost: give Grafana
# a copy of the dashboard whose "Xem camera trực tiếp" link points at the viewer's forwarded address.
if [ -n "${CODESPACE_NAME:-}" ] && [ -n "${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN:-}" ]; then
  # Inside the repo (git-ignored), not /tmp: /tmp is wiped when a Codespace restarts, and Docker brings
  # Grafana back before this script runs again.
  GRAFANA_DASHBOARDS_DIR="$PWD/.demo-runtime/grafana-dashboards"
  mkdir -p "$GRAFANA_DASHBOARDS_DIR"
  viewer="https://${CODESPACE_NAME}-8080.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN}/"
  sed "s#http://localhost:8080/#${viewer}#" monitoring/grafana/dashboards/caurong.json \
    > "$GRAFANA_DASHBOARDS_DIR/caurong.json"
  export GRAFANA_DASHBOARDS_DIR
fi

# Cameras, ingestion + viewer, inference, Prometheus, Grafana. The first run builds the images (several minutes).
docker compose -f docker-compose.accelerated.yml up -d --build

echo "Waiting for the first analysed frames..."
for _ in $(seq 1 120); do
  if curl -fsS http://127.0.0.1:8080/api/state 2>/dev/null | grep -q '"has_frame": true'; then
    break
  fi
  sleep 5
done

cat <<'EOF'

Demo is running.
  Live viewer  http://localhost:8080   (cameras, analysed frames, counts, drift)
  Grafana      http://localhost:3000   (monitoring dashboard and alerts)
  MLflow       http://localhost:5000   (experiments, model registry)
  Prometheus   http://localhost:9090
In a Codespace, open them from the PORTS tab.

Camera incident for the demo:  bash demo/incident.sh     (camera 8 goes dark after 20 s)
Back to normal:                bash demo/reset.sh
EOF
