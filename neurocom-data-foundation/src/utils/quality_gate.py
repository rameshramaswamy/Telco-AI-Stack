from pyspark.sql import DataFrame
from pyspark.sql.functions import col, count, when
from src.utils.logger import get_logger

logger = get_logger("QualityGate")

class DataQualityGuard:
    def __init__(self, df: DataFrame):
        self.df = df
        self.total_count = df.count()

    def check_null_threshold(self, column: str, threshold: float = 0.05) -> bool:
        """
        Fail if more than X% of rows have nulls in a critical column.
        """
        null_count = self.df.filter(col(column).isNull()).count()
        error_rate = null_count / self.total_count if self.total_count > 0 else 0.0
        
        if error_rate > threshold:
            logger.error(f"DQ FAILURE: Column '{column}' has {error_rate:.2%} nulls (Threshold: {threshold:.2%})")
            return False
        return True

    def check_value_range(self, column: str, min_val=0, max_val=None) -> bool:
        """
        Fail if values fall outside physical reality (e.g., negative duration).
        """
        condition = (col(column) < min_val)
        if max_val:
            condition = condition | (col(column) > max_val)
            
        bad_rows = self.df.filter(condition).count()
        if bad_rows > 0:
            logger.error(f"DQ FAILURE: Column '{column}' has {bad_rows} invalid values (Range: {min_val}-{max_val})")
            return False
        return True

    def validate_silver_requirements(self) -> bool:
        """
        Run the suite of Silver Layer checks.
        """
        if self.total_count == 0:
            logger.warning("DQ WARNING: Empty batch.")
            return True

        # 1. Critical Keys must exist
        if not self.check_null_threshold("user_id", threshold=0.01): return False
        if not self.check_null_threshold("tower_id", threshold=0.10): return False

        # 2. Physics check (Data usage cannot be negative)
        if not self.check_value_range("data_usage_mb", min_val=0): return False
        
        logger.info("DQ SUCCESS: Batch passed all quality gates.")
        return True