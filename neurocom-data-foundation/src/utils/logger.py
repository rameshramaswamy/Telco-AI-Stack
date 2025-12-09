import logging
import json
import sys
import socket

class EnterpriseFormatter(logging.Formatter):
    """Formats logs as JSON for Splunk/ELK/Datadog ingestion."""
    def format(self, record):
        log_record = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "service": "neurocom-data",
            "module": record.name,
            "host": socket.gethostname(),
            "message": record.getMessage(),
            "correlation_id": getattr(record, "correlation_id", "n/a")
        }
        if record.exc_info:
            log_record["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_record)

def get_logger(name):
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(EnterpriseFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger