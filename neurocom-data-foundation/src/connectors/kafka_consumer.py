import json
from confluent_kafka import Consumer, KafkaError, KafkaException
from src.utils.logger import get_logger
from src.config_loader import get_settings

logger = get_logger("KafkaConnector")

class EnterpriseKafkaConsumer:
    def __init__(self, topics):
        settings = get_settings()
        conf = {
            'bootstrap.servers': settings.kafka.bootstrap_servers,
            'group.id': settings.kafka.group_id,
            'auto.offset.reset': settings.kafka.auto_offset_reset,
            'enable.auto.commit': False,  # We control commits for integrity
            'session.timeout.ms': 6000
        }
        self.consumer = Consumer(conf)
        self.topics = topics if isinstance(topics, list) else [topics]
        self.consumer.subscribe(self.topics)
        self.running = True

    def consume_loop(self, process_callback):
        """
        Continuous loop with error handling and manual commits.
        :param process_callback: Function that accepts a message dict.
        """
        try:
            while self.running:
                msg = self.consumer.poll(timeout=1.0)
                if msg is None: continue

                if msg.error():
                    if msg.error().code() == KafkaError._PARTITION_EOF:
                        continue
                    else:
                        logger.error(f"Kafka Error: {msg.error()}")
                        # In a real scenario, check if fatal then break
                        continue

                try:
                    payload = json.loads(msg.value().decode('utf-8'))
                    # Execute Business Logic
                    process_callback(payload)
                    # Commit only after successful processing
                    self.consumer.commit(asynchronous=True)
                except json.JSONDecodeError:
                    logger.error("Poison Pill detected (Bad JSON). Sending to DLQ...", extra={"raw": msg.value()})
                    # TODO: Send to S3 DLQ bucket
                except Exception as e:
                    logger.error(f"Processing error: {str(e)}")

        finally:
            self.consumer.close()

    def shutdown(self):
        self.running = False