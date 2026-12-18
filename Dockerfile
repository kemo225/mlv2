FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/app \
    MPLCONFIGDIR=/tmp/matplotlib \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    METRICS_PORT=8000 \
    METRICS_ADDRESS=0.0.0.0

WORKDIR /app

# Install the pinned dependencies before copying application files so Docker
# can reuse this layer when only the app or model artifacts change.
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/requirements.txt

# Streamlit and Matplotlib can create runtime cache files, so run as an
# unprivileged user with writable home and temporary directories.
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /home/app --create-home app \
    && mkdir -p /tmp/matplotlib \
    && chown -R app:app /home/app /tmp/matplotlib

COPY --chown=app:app app.py /app/app.py
COPY --chown=app:app app_metrics.py /app/app_metrics.py
COPY --chown=app:app models/ /app/models/

USER app

EXPOSE 8501 8000

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--server.fileWatcherType=none", "--browser.gatherUsageStats=false"]
