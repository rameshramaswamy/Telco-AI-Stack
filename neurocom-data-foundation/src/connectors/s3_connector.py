import boto3
from botocore.exceptions import NoCredentialsError
from src.utils.logger import logger

class S3Connector:
    def __init__(self, config):
        """
        Init S3 Client compatible with AWS S3 and MinIO.
        """
        self.s3_client = boto3.client(
            's3',
            endpoint_url=config['storage'].get('endpoint_url'),
            aws_access_key_id=config['storage'].get('access_key'),
            aws_secret_access_key=config['storage'].get('secret_key'),
            region_name=config['storage'].get('region')
        )
        self.bucket = config['storage']['bucket_name']

    def upload_file(self, file_path, object_name=None):
        if object_name is None:
            object_name = file_path.split('/')[-1]

        try:
            self.s3_client.upload_file(file_path, self.bucket, object_name)
            logger.info(f"Uploaded {file_path} to s3://{self.bucket}/{object_name}")
            return True
        except FileNotFoundError:
            logger.error("The file was not found")
            return False
        except NoCredentialsError:
            logger.error("Credentials not available")
            return False

    def list_objects(self, prefix=""):
        try:
            response = self.s3_client.list_objects_v2(Bucket=self.bucket, Prefix=prefix)
            if 'Contents' in response:
                return [obj['Key'] for obj in response['Contents']]
            return []
        except Exception as e:
            logger.error(f"Error listing objects: {e}")
            return []