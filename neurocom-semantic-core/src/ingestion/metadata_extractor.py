import re
from typing import Dict, Any

class TelcoMetadataExtractor:
    """
    Extracts structured data from unstructured text using Regex rules 
    (Faster and cheaper than using LLM for extraction).
    """
    
    PATTERNS = {
        "error_code": re.compile(r"(?:Error|Code|Err)\s?[-:]?\s?(\d{3,5})", re.IGNORECASE),
        "ip_address": re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
        "device_model": re.compile(r"\b([A-Z]{2,5}-\d{3,4}[A-Z]?)\b"), # Matches things like ZX-400, RT-500
        "vendor": re.compile(r"\b(Nokia|Ericsson|Huawei|Cisco|Juniper)\b", re.IGNORECASE)
    }

    @staticmethod
    def extract(text: str, existing_meta: Dict[str, Any] = None) -> Dict[str, Any]:
        meta = existing_meta.copy() if existing_meta else {}
        
        for key, pattern in TelcoMetadataExtractor.PATTERNS.items():
            matches = pattern.findall(text)
            if matches:
                # Store unique matches only
                meta[key] = list(set([m.upper() if isinstance(m, str) else m for m in matches]))
                
        # Inference: If we found an Error Code, tag category as Troubleshooting
        if "error_code" in meta:
            meta["category"] = "Troubleshooting"
            
        return meta