import time
import asyncio
from concurrent.futures import ThreadPoolExecutor
from src.core.embedding_engine import EmbeddingEngine
from src.core.chunking_strategy import EnterpriseChunker
from src.vector_store.milvus_connector import MilvusStore
from src.ingestion.metadata_extractor import TelcoMetadataExtractor  # <-- NEW IMPORT
from src.utils.logger import get_logger

logger = get_logger("PipelineOrchestrator")

class IngestionPipeline:
    def __init__(self):
        self.embedder = EmbeddingEngine()
        self.milvus = MilvusStore()
        self.chunker = EnterpriseChunker(chunk_size=512, overlap=50)
        self.executor = ThreadPoolExecutor(max_workers=4)

    async def process_document_async(self, text: str, base_metadata: dict):
        source = base_metadata.get("source", "unknown")
        
        # 1. Chunking
        loop = asyncio.get_running_loop()
        chunks = await loop.run_in_executor(self.executor, self.chunker.split_text, text)
        
        if not chunks:
            return False

        documents = []
        timestamp = int(time.time())
        
        # 2. OPTIMIZATION: Metadata Extraction per Chunk
        # We run this BEFORE embedding to enrich the data
        enriched_chunks_meta = []
        for chunk in chunks:
            # Combine doc level meta with chunk level extraction
            chunk_meta = TelcoMetadataExtractor.extract(chunk, base_metadata)
            enriched_chunks_meta.append(chunk_meta)

        # 3. Embedding
        vectors = await loop.run_in_executor(self.executor, self.embedder.embed_batch, chunks)

        # 4. Assembly
        for chunk, vector, meta in zip(chunks, vectors, enriched_chunks_meta):
            # Flatten lists for Milvus (Milvus Scalar fields handle primitive types best, 
            # for lists usually JSON string or Array type is used. Here simplified to string join for tags)
            
            # Helper to flatten list to string for basic Milvus filtering
            vendor_tag = ",".join(meta.get("vendor", []))
            
            documents.append({
                "vector": vector,
                "text": chunk,
                "source": meta.get("source"),
                "category": meta.get("category", "General"),
                "timestamp": timestamp,
                # In a real Schema, we would add specific fields for these. 
                # For now, we append to text or source for context, or rely on Hybrid Search later.
                "metadata_json": str(meta) 
            })

        # 5. Storage
        await loop.run_in_executor(self.executor, self.milvus.insert_documents, documents)
        
        logger.info(f"Ingested {len(documents)} enriched chunks from {source}")
        return True

    def run_batch_sync(self, documents_list):
        """Wrapper for synchronous calls (e.g., from cron jobs)"""
        asyncio.run(self._run_batch(documents_list))

    async def _run_batch(self, documents_list):
        tasks = [self.process_document_async(d['text'], d['metadata']) for d in documents_list]
        await asyncio.gather(*tasks)