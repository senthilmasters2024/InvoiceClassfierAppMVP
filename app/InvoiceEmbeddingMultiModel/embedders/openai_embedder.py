"""
OpenAI Embeddings implementation
"""
import numpy as np
from typing import Optional
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from core.base_embedder import BaseEmbedder


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI embeddings"""
    
    def __init__(self, model_name: str = "text-embedding-3-small", api_key: Optional[str] = None):
        """
        Initialize OpenAIEmbedder
        
        Args:
            model_name: OpenAI embedding model name
            api_key: OpenAI API key (or set OPENAI_API_KEY env var)
        """
        super().__init__(model_name)
        self.api_key = api_key
        self.client = None
        
        # Set dimensions based on model
        self.dimension_map = {
            'text-embedding-3-small': 1536,
            'text-embedding-3-large': 3072,
            'text-embedding-ada-002': 1536
        }
        self.embedding_dim = self.dimension_map.get(model_name, 1536)
    
    def load_model(self):
        """Initialize OpenAI client"""
        if self.is_loaded:
            return
        
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "openai not installed. "
                "Install with: pip install openai"
            )
        
        print(f"🔧 Initializing OpenAI client for {self.model_name}...")
        
        self.client = OpenAI(api_key=self.api_key)
        self.is_loaded = True
        
        print(f"✅ Client initialized! Dimension: {self.embedding_dim}")
    
    def embed_text(self, text: str, task_type: Optional[str] = None) -> Optional[np.ndarray]:
        """
        Generate embedding for text using OpenAI API
        
        Args:
            text: Input text
            task_type: Not used for OpenAI embeddings
        
        Returns:
            Embedding vector as numpy array
        """
        if not self.is_loaded:
            self.load_model()
        
        if not self.validate_text(text):
            return None
        
        try:
            response = self.client.embeddings.create(
                input=text,
                model=self.model_name
            )
            embedding = np.array(response.data[0].embedding)
            return embedding
        except Exception as e:
            print(f"❌ OpenAI API error: {e}")
            return None
