"""
Sentence Transformers implementation
"""
import numpy as np
from typing import Optional
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from core.base_embedder import BaseEmbedder


class SentenceTransformerEmbedder(BaseEmbedder):
    """Sentence Transformers embedder"""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = None):
        """
        Initialize SentenceTransformerEmbedder

        Args:
            model_name: Sentence Transformers model identifier
            device: Device to use ('cuda', 'cpu', or None for auto-detect)
        """
        super().__init__(model_name)
        self.device = device or 'cpu'
        self.model = None
    
    def load_model(self):
        """Load the Sentence Transformer model"""
        if self.is_loaded:
            return
        
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )
        
        print(f"🔧 Loading {self.model_name} on {self.device}...")

        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        self.is_loaded = True

        print(f"✅ Model loaded! Dimension: {self.embedding_dim}")
    
    def embed_text(self, text: str, task_type: Optional[str] = None) -> Optional[np.ndarray]:
        """
        Generate embedding for text
        
        Args:
            text: Input text
            task_type: Not used for sentence transformers
        
        Returns:
            Embedding vector as numpy array
        """
        if not self.is_loaded:
            self.load_model()
        
        if not self.validate_text(text):
            return None
        
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding
