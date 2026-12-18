# Docker deployment

The Streamlit application runs in the `air-quality-app` container on port 8501, with a Prometheus metrics endpoint on port 8000. Prometheus and Grafana run in their own containers with persistent named volumes. The image uses Python 3.11 and the pinned dependencies in `requirements.txt`. It copies `app.py`, `app_metrics.py`, and the runtime files from `models/`; it excludes the original training dataset and notebook. No model training occurs at startup, and the app has no persistent writable data, so Compose does not mount a volume for it.

## Dependency compatibility

The serialized estimator records scikit-learn `1.9.0` in its pickle state, so `requirements.txt` pins that version to match the model instead of the previous `1.3.2` pin. The notebook does not preserve a usable record of the Python, NumPy, pandas, or Joblib versions used to create the artifact. Python 3.11 is selected because scikit-learn 1.9.0 requires Python 3.11 or newer; the pinned NumPy 1.26.4, SciPy 1.13.1, Joblib 1.4.2, and threadpoolctl 3.5.0 meet scikit-learn's published minimums. The exact model load still needs runtime verification in the Docker image.

## Prerequisites

- Docker Desktop with the Linux container engine running
- Docker Compose v2 (`docker compose`)
- The complete `models/` directory, including the CSV and Joblib artifacts used by `app.py`

## Configure

Compose uses port 8501 and Streamlit's production settings by default. To override them, copy `.env.example` to `.env` and edit the values. `HOST_PORT` changes the host port; the Streamlit container continues to listen on port 8501.

## Build and start

From the project directory:

```bash
docker compose up -d --build
```

Open [http://localhost:8501](http://localhost:8501). Compose marks the container healthy after Streamlit responds to its health endpoint.

## Monitoring

Compose also starts Prometheus and Grafana alongside the app:

| Service | URL | Purpose |
| --- | --- | --- |
| Streamlit | [http://localhost:8501](http://localhost:8501) | Application UI |
| App metrics | [http://localhost:8000/metrics](http://localhost:8000/metrics) | Raw Prometheus exposition endpoint |
| Prometheus | [http://localhost:9090](http://localhost:9090) | Scrapes the app every 15 seconds |
| Grafana | [http://localhost:3000](http://localhost:3000) | Pre-provisioned dashboard |

Grafana uses the default credentials `admin` / `admin` unless `GRAFANA_ADMIN_USER` and `GRAFANA_ADMIN_PASSWORD` are set in `.env`. The Prometheus datasource and the "Air Quality App - Prometheus Monitoring" dashboard are provisioned automatically from `monitoring/grafana/provisioning` and `monitoring/grafana/dashboards`; no manual setup is needed.

The app exports `airquality_*` metrics for uptime, page views, prediction count, prediction value distribution, prediction latency, errors, model metadata, and dataset statistics. Standard Python process metrics (CPU, memory, GC) are included as well. Prometheus and Grafana data persist in named volumes, so `docker compose down` keeps history; add `-v` to remove it.

To change the exposed ports or Grafana credentials, copy `.env.example` to `.env` and edit `METRICS_HOST_PORT`, `PROMETHEUS_PORT`, `GRAFANA_PORT`, `GRAFANA_ADMIN_USER`, and `GRAFANA_ADMIN_PASSWORD`.

Check its state:

```bash
docker compose ps
```

Follow application logs:

```bash
docker compose logs -f air-quality-app
```

## Stop, restart, and rebuild

Stop and remove the container:

```bash
docker compose down
```

Restart the existing container:

```bash
docker compose restart air-quality-app
```

Rebuild and start after changing code, dependencies, or model artifacts:

```bash
docker compose up -d --build
```

## Troubleshooting

- **Docker cannot connect to its engine:** Start Docker Desktop and wait until its Linux engine is ready, then retry the Compose command.
- **Port 8501 is already in use:** Set `HOST_PORT` in `.env` to an available host port and open `http://localhost:<HOST_PORT>`. Rebuilding is not required.
- **The container is unhealthy or exits during startup:** Inspect `docker compose logs --tail=100 air-quality-app`. Missing files under `models/` and Joblib/scikit-learn version incompatibilities are reported by the app. The dependency pins are in `requirements.txt`.
- **The container runs out of memory:** The app loads the cleaned data and the serialized model into memory; allow sufficient memory for this dataset and model.
- **Changes do not appear:** Run `docker compose up -d --build` to rebuild the image from the current project files.
