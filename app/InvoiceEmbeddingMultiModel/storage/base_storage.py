"""
Base storage interface
"""
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List


class BaseStorage(ABC):
    """Abstract base class for storage operations"""
    
    def __init__(self):
        """Initialize storage"""
        self.is_connected = False
    
    @abstractmethod
    def connect(self):
        """Establish connection to storage"""
        pass
    
    @abstractmethod
    def disconnect(self):
        """Close connection to storage"""
        pass
    
    @abstractmethod
    def test_connection(self) -> bool:
        """
        Test if connection is alive
        
        Returns:
            True if connected, False otherwise
        """
        pass
    
    def ensure_connected(self):
        """Ensure connection is established"""
        if not self.is_connected:
            self.connect()
