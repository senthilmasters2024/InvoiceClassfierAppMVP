"""
Google EmbeddingGemma implementation
"""
import torch
from transformers import AutoTokenizer, AutoModel
import numpy as np
from typing import Optional
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from core.base_embedder import BaseEmbedder


class GemmaEmbedder(BaseEmbedder):
    """Google EmbeddingGemma embedder"""
    
    def __init__(self, model_name: str = "google/embeddinggemma-300m", device: str = None):
        """
        Initialize GemmaEmbedder
        
        Args:
            model_name: HuggingFace model identifier
            device: Device to use ('cuda', 'cpu', or None for auto-detect)
        """
        super().__init__(model_name)
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = None
        self.model = None
        self.max_length = 512
    
    def load_model(self):
        """Load the EmbeddingGemma model"""
        if self.is_loaded:
            return
        
        print(f"🔧 Loading {self.model_name} on {self.device}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name, trust_remote_code=True)
        self.model.to(self.device)
        self.model.eval()
        
        self.embedding_dim = self.model.config.hidden_size
        self.is_loaded = True
        
        print(f"✅ Model loaded! Dimension: {self.embedding_dim}")
    
    def embed_text(self, text: str, task_type: Optional[str] = "retrieval_document") -> Optional[np.ndarray]:
        """
        Generate embedding for text
        
        Args:
            text: Input text
            task_type: Task prefix (retrieval_document, retrieval_query, classification, etc.)
        
        Returns:
            Embedding vector as numpy array
        """
        if not self.is_loaded:
            self.load_model()
        
        if not self.validate_text(text):
            return None
        
        # Add task-specific prefix
        prefixed_text = f"{task_type}: {text}" if task_type else text
        
        # Tokenize
        inputs = self.tokenizer(
            prefixed_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length
        ).to(self.device)
        
        # Generate embedding
        with torch.no_grad():
            outputs = self.model(**inputs)
            # Mean pooling over sequence
            embeddings = outputs.last_hidden_state.mean(dim=1)
        
        return embeddings.cpu().numpy()[0]
    
    def set_max_length(self, max_length: int):
        """Set maximum sequence length"""
        self.max_length = max_length
