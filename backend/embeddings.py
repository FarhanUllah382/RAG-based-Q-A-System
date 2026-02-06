import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

def build_faiss_index(chunks, model=None):
    """Build FAISS index with optimized configuration"""
    if model is None:
        model = SentenceTransformer("all-MiniLM-L6-v2")
    
    # Encode chunks in batches for better performance
    batch_size = 32
    embeddings = []
    
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        batch_embeddings = model.encode(batch, show_progress_bar=False)
        embeddings.extend(batch_embeddings)
    
    embeddings = np.array(embeddings).astype("float32")
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    
    # Use more efficient index for larger datasets
    if len(chunks) > 100:
        # Use IVF (Inverted File) index for faster search
        nlist = min(100, len(chunks) // 10)  # Number of clusters
        quantizer = faiss.IndexFlatL2(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist)
        
        # Train the index
        index.train(embeddings)
        index.add(embeddings)
        
        # Set search parameters for better speed/accuracy tradeoff
        index.nprobe = min(10, nlist)  # Number of clusters to search
    else:
        # Use flat index for small datasets
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)

    return index, model
