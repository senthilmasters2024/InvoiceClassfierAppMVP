"""
Base class for all document readers
"""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional


class BaseDocumentReader(ABC):
    """Abstract base class for document readers"""
    
    @abstractmethod
    def can_read(self, file_path: Path) -> bool:
        """
        Check if this reader can handle the file
        
        Args:
            file_path: Path to file
        
        Returns:
            True if reader can handle this file type
        """
        pass
    
    @abstractmethod
    def read(self, file_path: Path) -> Optional[str]:
        """
        Read and extract text from file
        
        Args:
            file_path: Path to file
        
        Returns:
            Extracted text or None if failed
        """
        pass
    
    @abstractmethod
    def get_supported_extensions(self) -> list:
        """
        Get list of supported file extensions
        
        Returns:
            List of extensions (e.g., ['.txt', '.md'])
        """
        pass
    
    def validate_file(self, file_path: Path) -> bool:
        """Validate file exists and is readable"""
        return file_path.exists() and file_path.is_file()
