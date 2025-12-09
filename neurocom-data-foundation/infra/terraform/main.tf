provider "aws" {
  region = "us-east-1"
}

# 1. S3 Bucket for the Lakehouse (Data Lake)
resource "aws_s3_bucket" "neurocom_lake" {
  bucket = "neurocom-lake-prod-v1"
  
  tags = {
    Name        = "NeuroCom Lakehouse"
    Environment = "Production"
  }
}

resource "aws_s3_bucket_versioning" "versioning" {
  bucket = aws_s3_bucket.neurocom_lake.id
  versioning_configuration {
    status = "Enabled"
  }
}

# 2. ECR Repository for Docker Images
resource "aws_ecr_repository" "neurocom_repo" {
  name                 = "neurocom/data-foundation"
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }
}

# 3. Security Group for Spark Cluster
resource "aws_security_group" "spark_sg" {
  name        = "neurocom-spark-sg"
  description = "Allow inbound traffic for Spark drivers"
  vpc_id      = "vpc-xxxxxxx" # Replace with actual VPC ID

  ingress {
    description = "Spark UI"
    from_port   = 4040
    to_port     = 4040
    protocol    = "tcp"
    cidr_blocks = ["10.0.0.0/8"] # Internal Network
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# KMS Key for Encryption at Rest
resource "aws_kms_key" "lake_key" {
  description             = "KMS key for NeuroCom Data Lake"
  deletion_window_in_days = 10
}

# S3 Bucket with Enterprise Security Controls
resource "aws_s3_bucket" "neurocom_lake" {
  bucket = "neurocom-lake-prod-v1"
}

resource "aws_s3_bucket_server_side_encryption_configuration" "encrypt" {
  bucket = aws_s3_bucket.neurocom_lake.id
  rule {
    apply_server_side_encryption_by_default {
      kms_master_key_id = aws_kms_key.lake_key.arn
      sse_algorithm     = "aws:kms"
    }
  }
}

resource "aws_s3_bucket_public_access_block" "block_public" {
  bucket = aws_s3_bucket.neurocom_lake.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# IAM Role for K8s Service Account (IRSA)
# This allows pods to access S3 without hardcoded keys
resource "aws_iam_role" "neurocom_pod_role" {
  name = "neurocom_pod_role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action = "sts:AssumeRoleWithWebIdentity"
      Effect = "Allow"
      Principal = {
        Federated = "arn:aws:iam::ACCOUNT_ID:oidc-provider/oidc.eks.region.amazonaws.com/id/EXAMPLED539D4633E53DE1B71EXAMPLE"
      }
    }]
  })
}

resource "aws_iam_policy" "lake_access" {
  name        = "neurocom_lake_access"
  description = "Allow Read/Write to Lake"
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Action = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"]
        Effect = "Allow"
        Resource = [
          aws_s3_bucket.neurocom_lake.arn,
          "${aws_s3_bucket.neurocom_lake.arn}/*"
        ]
      },
      {
         Action = ["kms:Decrypt", "kms:GenerateDataKey"]
         Effect = "Allow"
         Resource = [aws_kms_key.lake_key.arn]
      }
    ]
  })
}