from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility, MilvusException
from tenacity import retry, stop_after_attempt, wait_exponential
from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger("MilvusConnector")

class MilvusStore:
    def __init__(self):
        self.config = load_config().vector_store
        self.connect()
        self.collection_name = self.config.collection_name
        self._ensure_collection_and_index()

    @retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=2, max=10))
    def connect(self):
        try:
            connections.connect(
                alias="default", 
                host=self.config.host, 
                port=self.config.port
            )
            logger.info("Connected to Milvus.")
        except Exception as e:
            logger.error(f"Milvus connection failed: {e}")
            raise

    def _ensure_collection_and_index(self):
        if not utility.has_collection(self.collection_name):
            logger.info(f"Initializing Schema for {self.collection_name}")
            
            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.config.embedding_dim),
                # Storing text in Milvus simplifies retrieval (no need for secondary DB lookup for chunks)
                FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=6000), 
                FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=512),
                FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=100),
                FieldSchema(name="timestamp", dtype=DataType.INT64)
            ]
            schema = CollectionSchema(fields, "Telco Semantic Memory")
            self.collection = Collection(self.collection_name, schema)
            
            # ENTERPRISE INDEX: HNSW
            # M: Max connections per node (Memory consumption vs Speed)
            # efConstruction: Build accuracy (Higher = slower build, better search)
            index_params = {
                "metric_type": self.config.metric_type,
                "index_type": "HNSW",
                "params": {"M": 16, "efConstruction": 200}
            }
            self.collection.create_index(field_name="vector", index_params=index_params)
            logger.info("HNSW Index created.")
        else:
            self.collection = Collection(self.collection_name)
            self.collection.load()

    def insert_documents(self, documents: list):
        if not documents: return
        
        data = [
            [doc['vector'] for doc in documents],
            [doc['text'] for doc in documents],
            [doc['source'] for doc in documents],
            [doc['category'] for doc in documents],
            [doc.get('timestamp', 0) for doc in documents]
        ]
        
        res = self.collection.insert(data)
        self.collection.flush() # Ensure data is visible
        logger.info(f"Persisted {len(documents)} vectors. IDs: {res.primary_keys[:2]}...")

    def search(self, query_vector, top_k=5, category_filter=None):
        # HNSW Search Parameters
        # ef: Search accuracy/latency trade-off
        search_params = {"metric_type": self.config.metric_type, "params": {"ef": 64}}
        
        expr = f"category == '{category_filter}'" if category_filter else None
        
        try:
            results = self.collection.search(
                data=[query_vector], 
                anns_field="vector", 
                param=search_params, 
                limit=top_k, 
                expr=expr,
                output_fields=["text", "source", "category"]
            )
            return results
        except MilvusException as e:
            logger.error(f"Search failed: {e}")
            return []