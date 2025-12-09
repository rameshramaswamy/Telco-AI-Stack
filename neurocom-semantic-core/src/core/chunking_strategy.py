import re
from typing import List

class EnterpriseChunker:
    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap
        # Split by paragraph first, then sentence, then words
        self.separators = ["\n\n", "\n", ".", " ", ""]

    def split_text(self, text: str) -> List[str]:
        """
        Recursively splits text to ensure chunks fit within the token limit 
        while preserving semantic structure.
        """
        final_chunks = []
        if not text:
            return []

        # Simple recursive implementation for the demo
        # In prod, we'd use LangChain's RecursiveCharacterTextSplitter logic
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            
            if end >= len(text):
                final_chunks.append(text[start:])
                break
            
            # Find the last separator within the limit to break cleanly
            found_sep = False
            for sep in self.separators:
                last_sep_index = text.rfind(sep, start, end)
                if last_sep_index != -1 and last_sep_index > start:
                    end = last_sep_index + len(sep)
                    found_sep = True
                    break
            
            chunk = text[start:end].strip()
            if chunk:
                final_chunks.append(chunk)
            
            # Move forward minus overlap to maintain context
            start = end - self.overlap
            
        return final_chunks