from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig
from src.utils.logger import get_logger

logger = get_logger("EnterprisePII")

class PIIProtector:
    _instance = None

    def __init__(self):
        self.analyzer = AnalyzerEngine()
        self.anonymizer = AnonymizerEngine()
        self._register_custom_recognizers()
        
        # Extended Entity List
        self.entities = [
            "PHONE_NUMBER", "EMAIL_ADDRESS", "CREDIT_CARD", "US_SSN", "IP_ADDRESS",
            "TELCO_IMEI", "TELCO_IMSI", "TELCO_ACCT"
        ]

    def _register_custom_recognizers(self):
        """
        Injects Telco-specific regex patterns into Presidio.
        """
        # 1. IMEI (15 digits, often validated by Luhn but regex is a good start)
        imei_pattern = Pattern(name="imei_pattern", regex=r"\b\d{15}\b", score=0.5)
        imei_recognizer = PatternRecognizer(
            supported_entity="TELCO_IMEI",
            patterns=[imei_pattern],
            context=["imei", "device id", "serial"]
        )
        self.analyzer.registry.add_recognizer(imei_recognizer)

        # 2. IMSI (15 digits, starts with MCC/MNC - simplified here)
        imsi_pattern = Pattern(name="imsi_pattern", regex=r"\b(310|404)\d{12}\b", score=0.6)
        imsi_recognizer = PatternRecognizer(
            supported_entity="TELCO_IMSI",
            patterns=[imsi_pattern],
            context=["imsi", "sim id"]
        )
        self.analyzer.registry.add_recognizer(imsi_recognizer)

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = PIIProtector()
        return cls._instance

    def sanitize(self, text: str) -> str:
        if not text: return ""

        # 1. Analyze with Custom Recognizers
        results = self.analyzer.analyze(
            text=text,
            entities=self.entities,
            language='en'
        )

        # 2. Anonymize
        # We mask custom entities differently
        anonymized_result = self.anonymizer.anonymize(
            text=text,
            analyzer_results=results,
            operators={
                "DEFAULT": OperatorConfig("replace", {"new_value": "<REDACTED>"}),
                "TELCO_IMEI": OperatorConfig("replace", {"new_value": "<IMEI>"}),
                "TELCO_IMSI": OperatorConfig("replace", {"new_value": "<IMSI>"}),
                "PHONE_NUMBER": OperatorConfig("mask", {
                    "type": "mask", 
                    "masking_char": "*", 
                    "chars_to_ignore": [], 
                    "from_end": 4
                }) # Turn +15550199 into *******0199
            }
        )
        
        if len(results) > 0:
            logger.info(f"🛡️ Redacted {len(results)} entities (Types: {[r.entity_type for r in results]})")
            
        return anonymized_result.text