"""
Factory for creating embedder instances
"""
from typing import Optional
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from core.base_embedder import BaseEmbedder
from embedders.gemma_embedder import GemmaEmbedder
from embedders.sentence_transformer_embedder import SentenceTransformerEmbedder
from embedders.openai_embedder import OpenAIEmbedder
from utils.config import Config


class EmbedderFactory:
    """Factory to create appropriate embedder based on model name"""
    
    # Registry of available embedders
    EMBEDDER_REGISTRY = {
        'gemma': GemmaEmbedder,
        'embeddinggemma': GemmaEmbedder,
        'sentence-transformer': SentenceTransformerEmbedder,
        'all-minilm': SentenceTransformerEmbedder,
        'openai': OpenAIEmbedder,
        'text-embedding': OpenAIEmbedder,
    }
    
    @staticmethod
    def create(model_name: str, **kwargs) -> BaseEmbedder:
        """
        Create embedder instance based on model name

        Args:
            model_name: Model identifier
            **kwargs: Additional arguments for embedder constructor

        Returns:
            BaseEmbedder instance

        Raises:
            ValueError: If model type is unknown
        """
        # Use device from config if not specified
        if 'device' not in kwargs:
            kwargs['device'] = Config.DEVICE

        model_name_lower = model_name.lower()

        # Find matching embedder class
        for key, embedder_class in EmbedderFactory.EMBEDDER_REGISTRY.items():
            if key in model_name_lower:
                return embedder_class(model_name, **kwargs)

        # Default to Gemma if contains 'google'
        if 'google' in model_name_lower:
            return GemmaEmbedder(model_name, **kwargs)

        raise ValueError(
            f"Unknown model type: {model_name}. "
            f"Supported types: {list(EmbedderFactory.EMBEDDER_REGISTRY.keys())}"
        )
    
    @staticmethod
    def get_available_models() -> dict:
        """Get list of pre-configured available models"""
        return {
            'Google EmbeddingGemma': [
                'google/embeddinggemma-300m'
            ],
            'Sentence Transformers': [
                'sentence-transformers/all-MiniLM-L6-v2',
                'sentence-transformers/all-mpnet-base-v2'
            ],
            'OpenAI': [
                'text-embedding-3-small',
                'text-embedding-3-large',
                'text-embedding-ada-002'
            ]
        }
    
    @staticmethod
    def list_available_models_flat() -> list:
        """Get flat list of all available model names"""
        models = []
        for category_models in EmbedderFactory.get_available_models().values():
            models.extend(category_models)
        return models

