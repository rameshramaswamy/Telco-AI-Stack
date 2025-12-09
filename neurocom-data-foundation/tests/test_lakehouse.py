import unittest
import shutil
import os
from src.lakehouse.gold_aggregate import GoldRefiner
from src.utils.spark_session import get_spark_session

class TestLakehouse(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        # Use local temp dir for testing instead of S3
        cls.test_bucket = os.path.abspath("./test_lake_data")
        cls.spark = get_spark_session("Test")
        
    @classmethod
    def tearDownClass(cls):
        # Cleanup temp data
        if os.path.exists(cls.test_bucket):
            shutil.rmtree(cls.test_bucket)

    def test_gold_aggregation(self):
        # 1. Mock Silver Data
        data = [
            ("u1", 100, 300, "2023-10-01 10:00:00"),
            ("u1", 200, 150, "2023-10-01 12:00:00"),
            ("u2", 50, 500, "2023-10-01 11:00:00")
        ]
        columns = ["user_id", "data_usage_mb", "duration_sec", "timestamp"]
        df = self.spark.createDataFrame(data, columns)
        
        # Write Mock Silver
        silver_path = f"file://{self.test_bucket}/silver/cdrs"
        df.write.format("delta").save(silver_path)
        
        # 2. Run Refiner (Override S3 bucket path to local)
        refiner = GoldRefiner(s3_bucket=self.test_bucket)
        # Hack to point to local file system for test
        refiner.silver_path = silver_path 
        refiner.gold_path = f"file://{self.test_bucket}/gold/user_daily_features"
        
        refiner.process_daily_features()
        
        # 3. Assert Gold Data
        df_gold = self.spark.read.format("delta").load(refiner.gold_path)
        
        # Check User 1 aggregation
        u1_data = df_gold.filter(df_gold.user_id == "u1").collect()[0]
        self.assertEqual(u1_data["total_data_usage_24h"], 300) # 100 + 200
        self.assertEqual(u1_data["total_calls"], 2)

if __name__ == '__main__':
    unittest.main()