from src.vector_store.milvus_connector import MilvusStore
from src.vector_store.reranker import EnterpriseReranker
from src.utils.logger import get_logger
from src.core.embedding_engine import EmbeddingEngine
from src.knowledge_graph.neo4j_connector import GraphManager
from src.ingestion.metadata_extractor import TelcoMetadataExtractor

logger = get_logger("SmartRetriever")

class SemanticRetriever:
    def __init__(self):
        self.milvus = MilvusStore()
        self.embedder = EmbeddingEngine()
        self.reranker = EnterpriseReranker()
        self.graph = GraphManager() 


    def _expand_query_with_graph(self, query: str) -> str:
        """
        If the query mentions a specific entity (e.g., Tower ID), 
        fetch its dependencies from Neo4j and append to query.
        """
        # 1. Extract Entities (Regex)
        meta = TelcoMetadataExtractor.extract(query)
        expanded_context = []

        # 2. Check for Device Models or Tower IDs
        if "device_model" in meta:
            for model in meta["device_model"]:
                # Graph Query: Find common issues or replacement parts for this model
                # (Simplified Cypher for demo)
                q = f"MATCH (d:Device {{model: '{model}'}})-[:HAS_ISSUE]->(i:Issue) RETURN i.description LIMIT 3"
                results = self.graph.run_query(q)
                for r in results:
                    expanded_context.append(r['i.description'])

        if expanded_context:
            # Append findings to the query to guide the vector search
            augmentation = " ".join(expanded_context)
            logger.info(f"Graph Expansion: Added '{augmentation}'")
            return f"{query} . Context: {augmentation}"
        
        return query
    
    def search(self, query: str, top_k: int = 5, use_reranker: bool = True):
        """
        Two-Stage Retrieval:
        1. Retrieve top_k * 3 candidates using fast HNSW Vector Search.
        2. Rerank the candidates using Cross-Encoder.
        """
        enhanced_query = self._expand_query_with_graph(query)
        # 1. Embed Query
        query_vec = self.embedder.embed_batch([enhanced_query])[0]

        # 2. Vector Search (Fetch more candidates than needed)
        candidate_limit = top_k * 4 if use_reranker else top_k
        
        milvus_results = self.milvus.search(query_vec, top_k=candidate_limit)
        
        if not milvus_results or len(milvus_results[0]) == 0:
            return []

        # Parse Milvus Results into clean dictionary list
        candidates = []
        for hit in milvus_results[0]:
            candidates.append({
                "text": hit.entity.get("text"),
                "source": hit.entity.get("source"),
                "category": hit.entity.get("category"),
                "vector_score": hit.score
            })

        # 3. Reranking (The Optimization)
        if use_reranker:
            final_results = self.reranker.rerank(query, candidates, top_k=top_k)
            logger.info(f"Reranking complete. Top score: {final_results[0]['relevance_score']:.4f}")
            return final_results
        
        return candidates