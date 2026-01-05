"""
Base class for all embedding models
"""
from abc import ABC, abstractmethod
import numpy as np
from typing import Optional


class BaseEmbedder(ABC):
    """Abstract base class for embedding models"""
    
    def __init__(self, model_name: str):
        """
        Initialize embedder
        
        Args:
            model_name: Name/identifier of the embedding model
        """
        self.model_name = model_name
        self.embedding_dim = None
        self.is_loaded = False
    
    @abstractmethod
    def load_model(self):
        """Load the embedding model"""
        pass
    
    @abstractmethod
    def embed_text(self, text: str, task_type: Optional[str] = None) -> Optional[np.ndarray]:
        """
        Generate embedding for text
        
        Args:
            text: Input text to embed
            task_type: Optional task type hint (e.g., 'retrieval_document', 'classification')
        
        Returns:
            Numpy array of embedding or None if failed
        """
        pass
    
    def get_dimension(self) -> int:
        """Get embedding dimension"""
        if self.embedding_dim is None:
            raise ValueError("Model not loaded - embedding dimension unknown")
        return self.embedding_dim
    
    def get_model_info(self) -> dict:
        """Get model information"""
        return {
            'model_name': self.model_name,
            'embedding_dimension': self.embedding_dim,
            'is_loaded': self.is_loaded
        }
    
    def validate_text(self, text: str) -> bool:
        """Validate input text"""
        return text is not None and isinstance(text, str) and len(text.strip()) > 0
