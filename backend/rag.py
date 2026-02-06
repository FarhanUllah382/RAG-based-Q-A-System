import faiss
import ollama
import numpy as np
import time
from typing import List, Optional

def semantic_search(query: str, chunks: List[str], index, model, k: int = 5, score_threshold: float = 0.0):
    """Perform semantic search with relevance filtering"""
    q_vec = model.encode([query]).astype("float32")
    faiss.normalize_L2(q_vec)

    # Search with more candidates to allow filtering
    search_k = min(k * 2, len(chunks))
    scores, indices = index.search(q_vec, search_k)
    
    # Filter by relevance score (lower is better for L2 distance)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1 and (score_threshold == 0.0 or score <= score_threshold):
            results.append(chunks[idx])
            if len(results) >= k:
                break
    
    return results[:k]

def answer_with_llm(context_chunks: List[str], question: str, timeout: int = 30) -> str:
    """Generate answer with timeout and error handling"""
    if not context_chunks:
        return "No relevant context found in the document."
    
    context = "\n\n".join(context_chunks)
    
    # Truncate context if too long to avoid token limits
    max_context_length = 4000
    if len(context) > max_context_length:
        context = context[:max_context_length] + "\n\n[Context truncated...]"

    prompt = f"""Answer the question using ONLY the provided context. Be concise and accurate.
If the answer is not found in the context, say "Not found in the document."

Context:
{context}

Question: {question}

Answer:"""

    try:
        start_time = time.time()
        response = ollama.chat(
            model="phi",
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.1}  # Lower temperature for more consistent answers
        )
        
        # Check if response took too long
        if time.time() - start_time > timeout:
            return "Response timeout. Please try again with a simpler question."
            
        return response["message"]["content"].strip()
        
    except Exception as e:
        return f"Error generating response: {str(e)}. Please try again."
