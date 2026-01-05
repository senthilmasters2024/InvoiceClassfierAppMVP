"""
Markdown file reader
"""
import re
from pathlib import Path
from typing import Optional
import sys

sys.path.append(str(Path(__file__).parent.parent))
from core.base_reader import BaseDocumentReader


class MdReader(BaseDocumentReader):
    """Reader for Markdown files"""
    
    def __init__(self, strip_formatting: bool = True):
        """
        Initialize MdReader
        
        Args:
            strip_formatting: If True, remove markdown formatting; if False, keep as-is
        """
        self.strip_formatting = strip_formatting
    
    def can_read(self, file_path: Path) -> bool:
        """Check if file is a .md file"""
        return file_path.suffix.lower() in ['.md', '.markdown']
    
    def read(self, file_path: Path) -> Optional[str]:
        """Read and optionally clean markdown file"""
        if not self.validate_file(file_path):
            return None
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            if self.strip_formatting:
                content = self._strip_markdown_formatting(content)
            
            return content.strip()
        except Exception as e:
            print(f"❌ Error reading {file_path}: {e}")
            return None
    
    def _strip_markdown_formatting(self, text: str) -> str:
        """Remove markdown formatting markers"""
        # Remove headers (# ## ###)
        text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
        
        # Remove bold/italic markers
        text = re.sub(r'\*\*\*([^*]+)\*\*\*', r'\1', text)  # Bold + Italic
        text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)      # Bold
        text = re.sub(r'\*([^*]+)\*', r'\1', text)          # Italic
        text = re.sub(r'___([^_]+)___', r'\1', text)        # Bold + Italic
        text = re.sub(r'__([^_]+)__', r'\1', text)          # Bold
        text = re.sub(r'_([^_]+)_', r'\1', text)            # Italic
        
        # Remove links but keep text [text](url) -> text
        text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
        
        # Remove images ![alt](url)
        text = re.sub(r'!\[([^\]]*)\]\([^\)]+\)', r'\1', text)
        
        # Remove code blocks
        text = re.sub(r'```[^`]*```', '', text, flags=re.DOTALL)
        text = re.sub(r'`([^`]+)`', r'\1', text)
        
        # Remove horizontal rules
        text = re.sub(r'^[-*_]{3,}$', '', text, flags=re.MULTILINE)
        
        # Remove list markers
        text = re.sub(r'^[\-\*\+]\s+', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\d+\.\s+', '', text, flags=re.MULTILINE)
        
        # Remove blockquotes
        text = re.sub(r'^>\s+', '', text, flags=re.MULTILINE)
        
        # Clean up extra whitespace
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        return text
    
    def get_supported_extensions(self) -> list:
        """Get supported extensions"""
        return ['.md', '.markdown']
