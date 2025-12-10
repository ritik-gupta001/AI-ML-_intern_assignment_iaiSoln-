import numpy as np
import faiss
from typing import List, Dict, Tuple


class VectorStore:
    """FAISS-based vector store for unified multi-modal search."""
    
    def __init__(self, embedding_dim: int = 3072):
        """
        Initialize vector store.
        
        Args:
            embedding_dim: Dimension of embedding vectors
        """
        self.embedding_dim = embedding_dim
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.documents = []
        self.embeddings = []
    
    def add_documents(self, documents: List[Dict], embeddings: List[List[float]]):
        """
        Add documents with their embeddings to the store.
        
        Args:
            documents: List of document dicts with content and metadata
            embeddings: List of embedding vectors
        """
        # Convert embeddings to numpy array
        embeddings_array = np.array(embeddings, dtype='float32')
        
        # Add to FAISS index
        self.index.add(embeddings_array)
        
        # Store documents and embeddings
        self.documents.extend(documents)
        self.embeddings.extend(embeddings)
        
        print(f"Added {len(documents)} documents to vector store (total: {len(self.documents)})")
    
    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Tuple[Dict, float]]:
        """
        Search for similar documents.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            
        Returns:
            List of (document, score) tuples
        """
        # Convert query to numpy array
        query_array = np.array([query_embedding], dtype='float32')
        
        # Search
        distances, indices = self.index.search(query_array, min(top_k, len(self.documents)))
        
        # Return documents with scores
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.documents):
                results.append((self.documents[idx], float(dist)))
        
        return results
    
    def clear(self):
        """Clear all data from the store."""
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.documents = []
        self.embeddings = []
        print("Vector store cleared")
    
    def get_stats(self) -> Dict:
        """Get statistics about the store."""
        type_counts = {}
        for doc in self.documents:
            doc_type = doc.get('type', 'unknown')
            type_counts[doc_type] = type_counts.get(doc_type, 0) + 1
        
        return {
            'total_documents': len(self.documents),
            'by_type': type_counts,
            'index_size': self.index.ntotal
        }
