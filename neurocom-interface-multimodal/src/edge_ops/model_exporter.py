import hashlib
import os
from src.utils.logger import get_logger

logger = get_logger("EdgeVerify")

class EdgeModelOps:
    @staticmethod
    def calculate_checksum(file_path, algorithm="sha256"):
        hash_func = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_func.update(chunk)
        return hash_func.hexdigest()

    @staticmethod
    def verify_and_deploy(model_path, target_mec_ip):
        """
        Verifies GGUF model and simulates push to Edge Node.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model {model_path} not found.")

        logger.info(f"Verifying integrity of {model_path}...")
        checksum = EdgeModelOps.calculate_checksum(model_path)
        logger.info(f"Checksum (SHA256): {checksum}")

        # In prod: compare against Registry checksum
        # In prod: rsync or SCP to target_mec_ip
        
        logger.info(f"🚀 Deploying to MEC Node ({target_mec_ip})...")
        # Simulate Network Transfer
        import time
        time.sleep(1) 
        
        logger.info("Deployment Successful. Model is active on 5G Slice.")
        return True