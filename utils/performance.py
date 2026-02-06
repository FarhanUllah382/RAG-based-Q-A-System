import time
import streamlit as st
from functools import wraps

def time_it(func_name="Operation"):
    """Decorator to time function execution and display in Streamlit"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            result = func(*args, **kwargs)
            end_time = time.time()
            
            duration = end_time - start_time
            if duration > 0.1:  # Only show if > 100ms
                st.caption(f"⏱️ {func_name}: {duration:.2f}s")
            
            return result
        return wrapper
    return decorator

def show_performance_metrics():
    """Display performance tips in sidebar"""
    with st.sidebar:
        st.subheader("🚀 Performance Tips")
        st.info("""
        **Speed Optimizations Active:**
        - ✅ Model caching
        - ✅ Query result caching (5 min)
        - ✅ LLM response caching (10 min)
        - ✅ Efficient FAISS indexing
        - ✅ Sentence-aware chunking
        - ✅ Batch embedding processing
        
        **For Best Performance:**
        - Keep documents under 50 pages
        - Use specific questions
        - Avoid repeated identical queries
        """)