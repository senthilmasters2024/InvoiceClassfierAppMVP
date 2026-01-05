"""
Factory for creating document reader instances
"""
from pathlib import Path
from typing import Optional, List
import sys

sys.path.append(str(Path(__file__).parent.parent))
from core.base_reader import BaseDocumentReader
from readers.txt_reader import TxtReader
from readers.md_reader import MdReader
from readers.json_reader import JsonReader
from readers.pdf_reader import PdfReader


class ReaderFactory:
    """Factory to create appropriate reader based on file type"""
    
    def __init__(self, json_strategy: str = 'auto', md_strip_formatting: bool = True):
        """
        Initialize ReaderFactory
        
        Args:
            json_strategy: Strategy for JSON extraction
            md_strip_formatting: Whether to strip markdown formatting
        """
        self.json_strategy = json_strategy
        self.md_strip_formatting = md_strip_formatting
        
        # Initialize readers
        self.readers = [
            TxtReader(),
            MdReader(strip_formatting=md_strip_formatting),
            JsonReader(strategy=json_strategy),
            PdfReader()
        ]
    
    def get_reader(self, file_path: Path) -> Optional[BaseDocumentReader]:
        """
        Get appropriate reader for file
        
        Args:
            file_path: Path to file
        
        Returns:
            Reader instance or None if no reader available
        """
        for reader in self.readers:
            if reader.can_read(file_path):
                return reader
        return None
    
    def read_file(self, file_path: Path) -> Optional[str]:
        """
        Read file using appropriate reader
        
        Args:
            file_path: Path to file
        
        Returns:
            Extracted text or None
        """
        reader = self.get_reader(file_path)
        if reader is None:
            print(f"❌ No reader available for {file_path.suffix}")
            return None
        
        return reader.read(file_path)
    
    def get_supported_extensions(self) -> List[str]:
        """Get all supported file extensions"""
        extensions = []
        for reader in self.readers:
            extensions.extend(reader.get_supported_extensions())
        return sorted(set(extensions))
    
    def update_json_strategy(self, strategy: str):
        """Update JSON extraction strategy"""
        for reader in self.readers:
            if isinstance(reader, JsonReader):
                reader.set_strategy(strategy)
                break
