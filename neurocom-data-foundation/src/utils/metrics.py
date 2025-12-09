from prometheus_client import start_http_server, Counter, Gauge, Histogram
import time

# Define standard Prometheus Metrics
ROWS_PROCESSED = Counter('neurocom_rows_processed_total', 'Total rows processed', ['pipeline_stage'])
PROCESSING_TIME = Histogram('neurocom_processing_seconds', 'Time spent processing batch', ['pipeline_stage'])
DATA_LAG = Gauge('neurocom_kafka_lag', 'Estimated Kafka Lag', ['topic'])

class MetricsServer:
    _server_started = False

    @classmethod
    def start(cls, port=9090):
        if not cls._server_started:
            start_http_server(port)
            cls._server_started = True
            print(f"Metrics server started on port {port}")

    @staticmethod
    def record_rows(count, stage):
        ROWS_PROCESSED.labels(pipeline_stage=stage).inc(count)

    @staticmethod
    def measure_time(stage):
        return PROCESSING_TIME.labels(pipeline_stage=stage).time()