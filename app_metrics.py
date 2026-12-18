import logging
import os
import threading
import time

from prometheus_client import Counter, Gauge, Histogram, start_http_server


logger = logging.getLogger(__name__)

METRICS_PORT = int(os.getenv("METRICS_PORT", "8000"))
METRICS_ADDRESS = os.getenv("METRICS_ADDRESS", "0.0.0.0")

APP_UP = Gauge("airquality_app_up", "Whether the Streamlit application is running")
APP_START_TIME = Gauge(
    "airquality_app_start_time_seconds", "Application start time as a Unix timestamp"
)
PAGE_VIEWS = Counter(
    "airquality_page_views_total", "Number of times each page was opened", ["page"]
)
PREDICTIONS = Counter(
    "airquality_predictions_total", "Number of AQI predictions requested"
)
PREDICTION_DURATION = Histogram(
    "airquality_prediction_duration_seconds",
    "Time spent producing an AQI prediction",
    buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0),
)
PREDICTION_AQI = Histogram(
    "airquality_prediction_aqi",
    "Distribution of predicted AQI values",
    buckets=(25, 50, 100, 150, 200, 300, 500),
)
LAST_PREDICTION_AQI = Gauge(
    "airquality_last_prediction_aqi", "Most recent predicted AQI value"
)
ERRORS = Counter("airquality_errors_total", "Application errors", ["type"])
MODEL_INFO = Gauge(
    "airquality_model_info", "Metadata about the loaded model", ["model_name"]
)
DATASET_RECORDS = Gauge(
    "airquality_dataset_records", "Number of records in the loaded dataset"
)
DATASET_COLUMNS = Gauge(
    "airquality_dataset_columns", "Number of columns in the loaded dataset"
)
DATASET_AVERAGE_AQI = Gauge(
    "airquality_dataset_average_aqi", "Average AQI in the loaded dataset"
)

_server_lock = threading.Lock()
_server_started = False


def start_metrics_server():
    global _server_started
    if _server_started:
        return
    with _server_lock:
        if _server_started:
            return
        try:
            start_http_server(METRICS_PORT, addr=METRICS_ADDRESS)
        except OSError as error:
            logger.warning("Prometheus metrics server could not start: %s", error)
            return
        APP_UP.set(1)
        APP_START_TIME.set(time.time())
        _server_started = True
        logger.info(
            "Prometheus metrics server listening on %s:%s/metrics",
            METRICS_ADDRESS,
            METRICS_PORT,
        )


def record_page_view(page):
    PAGE_VIEWS.labels(page=page).inc()


def record_dataset(dataframe):
    DATASET_RECORDS.set(len(dataframe))
    DATASET_COLUMNS.set(dataframe.shape[1])
    if "aqi" in dataframe.columns:
        DATASET_AVERAGE_AQI.set(float(dataframe["aqi"].mean()))


def record_model(model_name):
    MODEL_INFO.labels(model_name=str(model_name)).set(1)


def record_prediction(value, duration):
    PREDICTIONS.inc()
    PREDICTION_DURATION.observe(duration)
    PREDICTION_AQI.observe(value)
    LAST_PREDICTION_AQI.set(value)


def record_error(error_type):
    ERRORS.labels(type=error_type).inc()
