"""
Configuration management for the embedding system
"""
from pathlib import Path
from typing import Optional


class Config:
    """Central configuration for the embedding system"""
    
    # Database Configuration
    POSTGRES_CONFIG = {
        'host': 'postgres-server.postgres.database.azure.com',
        'database': 'kiebidz_senthil',
        'user': 'kiebidz_developer',
        'password': 'kiebidz@1234',
        'port': 5432
    }
    
    # Milvus Configuration
    MILVUS_CONFIG = {
        'host': 'localhost',
        'port': '19530'
    }
    
    # Paths
    BASE_DIR = Path(__file__).resolve().parent.parent
    TRAIN_DIR = BASE_DIR / "data" / "train"
    TEST_DIR = BASE_DIR / "data" / "test"
    RESULTS_DIR = BASE_DIR / "results"
    MODELS_DIR = BASE_DIR / "models"
    
    # Document Reading Settings
    JSON_STRATEGY = 'auto'  # auto, flatten, structured, invoice_fields
    MD_STRIP_FORMATTING = True
    
    # Embedding Settings
    DEFAULT_MODEL = "google/embeddinggemma-300m"
    DEFAULT_TASK_TYPE = "retrieval_document"
    MAX_TEXT_LENGTH = 2000  # Characters
    # Set to 'cpu' for RTX 5050 (sm_120) - PyTorch 2.6 doesn't support it yet
    # Change to 'cuda' when PyTorch adds sm_120 support
    DEVICE = "cpu"
    
    # Training Settings
    DEFAULT_K_NEIGHBORS = 3
    DEFAULT_TEXT_PERCENTAGE = 1.0  # Use 100% of text
    
    # Supported File Extensions
    SUPPORTED_EXTENSIONS = ['.txt', '.md', '.json', '.pdf']
    
    @classmethod
    def ensure_directories(cls):
        """Create necessary directories if they don't exist"""
        cls.TRAIN_DIR.mkdir(parents=True, exist_ok=True)
        cls.TEST_DIR.mkdir(parents=True, exist_ok=True)
        cls.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        cls.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def get_model_path(cls, model_name: str, text_percentage: float = 1.0) -> Path:
        """Get path for saved model"""
        model_slug = model_name.replace("/", "_").replace("-", "_")
        text_suffix = f"_top{int(text_percentage*100)}" if text_percentage < 1.0 else "_full"
        return cls.MODELS_DIR / f"knn_{model_slug}{text_suffix}.pkl"
    
    @classmethod
    def update_postgres_config(cls, **kwargs):
        """Update PostgreSQL configuration"""
        cls.POSTGRES_CONFIG.update(kwargs)
    
    @classmethod
    def update_milvus_config(cls, **kwargs):
        """Update Milvus configuration"""
        cls.MILVUS_CONFIG.update(kwargs)
