import os
from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache

class VectorStoreSettings(BaseSettings):
    host: str = Field(..., env="MILVUS_HOST")
    port: str = "19530"
    collection_name: str = "telco_docs_v1"
    embedding_dim: int = 1024 # BGE-M3
    index_type: str = "HNSW"
    metric_type: str = "COSINE"

class GraphSettings(BaseSettings):
    uri: str = Field(..., env="NEO4J_URI")
    user: str = Field("neo4j", env="NEO4J_USER")
    password: str = Field(..., env="NEO4J_PASSWORD")

class ModelSettings(BaseSettings):
    name: str = "BAAI/bge-m3"
    device: str = "cpu"
    batch_size: int = 32

class SemanticSettings(BaseSettings):
    env: str = Field("dev", env="APP_ENV")
    vector_store: VectorStoreSettings = VectorStoreSettings()
    knowledge_graph: GraphSettings = GraphSettings()
    model: ModelSettings = ModelSettings()

@lru_cache()
def load_config():
    return SemanticSettings()