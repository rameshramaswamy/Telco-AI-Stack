import unittest
import asyncio
from src.ingestion.pipeline_orchestrator import IngestionPipeline
from src.vector_store.retriever import SemanticRetriever # <-- Update import

class TestEnterpriseSemanticCore(unittest.TestCase):
    
    def setUp(self):
        self.pipeline = IngestionPipeline()
        self.retriever = SemanticRetriever() # Use new Smart Retriever

    def test_reranking_accuracy(self):
        # 1. Ingest Confusing Data
        docs = [
            {"text": "Error 505: HTTP Version Not Supported.", "metadata": {"source": "HTTP_Guide"}},
            {"text": "Error 500: Internal Server Error.", "metadata": {"source": "Server_Guide"}},
            {"text": "The router model 505 is a high speed device.", "metadata": {"source": "Hardware_Guide"}}
        ]
        
        self.pipeline.run_batch_sync(docs)
        
        # 2. Query specifically for the Error
        query = "What does Error 505 mean?"
        
        # 3. Search
        results = self.retriever.search(query, top_k=1, use_reranker=True)
        
        print(f"\nQuery: {query}")
        print(f"Top Result: {results[0]['text']}")
        print(f"Source: {results[0]['source']}")
        
        # 4. Assert
        # Without reranking, "router model 505" often comes up due to number frequency.
        # With reranking, the context "What does... mean" pushes the definition to the top.
        self.assertIn("HTTP Version", results[0]['text'])

def test_graph_rag_expansion(self):
        # 1. Setup Graph Data (Mocking Neo4j response or ensuring data exists)
        # Assuming Neo4j has: (:Device {model: 'ZX-99'})-[:HAS_ISSUE]->(:Issue {description: 'Overheating due to fan failure'})
        
        # 2. Query
        query = "How to fix ZX-99?"
        
        # 3. Search
        # The Retriever should extract "ZX-99", hit Neo4j, find "Overheating", 
        # and add it to the vector search context.
        results = self.retriever.search(query, top_k=1)
        
        print(f"\nOriginal Query: {query}")
        # If GraphRAG works, it might retrieve documents about 'fans' or 'overheating' 
        # even if the user didn't type them.
        if results:
            print(f"Top Result: {results[0]['text']}")

def test_cache_hit(self):
    query = "Common router errors"
    
    # First call (Miss)
    t0 = time.time()
    _ = self.embedder.embed_text(query)
    t1 = time.time()
    
    # Second call (Hit)
    t2 = time.time()
    _ = self.embedder.embed_text(query)
    t3 = time.time()
    
    print(f"\nEmbedding Time - Cold: {t1-t0:.4f}s | Cached: {t3-t2:.4f}s")
    self.assertTrue((t3-t2) < (t1-t0))

if __name__ == "__main__":
    unittest.main()