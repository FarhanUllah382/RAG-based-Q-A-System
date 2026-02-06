import re
from typing import List

def chunking(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    """
    Improved chunking with sentence awareness and better overlap handling
    """
    # Clean and normalize text
    text = re.sub(r'\s+', ' ', text.strip())
    
    # Split into sentences using regex (handles multiple sentence endings)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    
    chunks = []
    current_chunk = ""
    current_size = 0
    
    for sentence in sentences:
        sentence_words = len(sentence.split())
        
        # If adding this sentence would exceed chunk size, finalize current chunk
        if current_size + sentence_words > chunk_size and current_chunk:
            chunks.append(current_chunk.strip())
            
            # Start new chunk with overlap from previous chunk
            if overlap > 0:
                words = current_chunk.split()
                overlap_text = " ".join(words[-overlap:]) if len(words) > overlap else current_chunk
                current_chunk = overlap_text + " " + sentence
                current_size = len(current_chunk.split())
            else:
                current_chunk = sentence
                current_size = sentence_words
        else:
            # Add sentence to current chunk
            if current_chunk:
                current_chunk += " " + sentence
            else:
                current_chunk = sentence
            current_size += sentence_words
    
    # Add the last chunk if it has content
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    
    # Filter out very small chunks (less than 50 words)
    chunks = [chunk for chunk in chunks if len(chunk.split()) >= 50]
    
    return chunks
