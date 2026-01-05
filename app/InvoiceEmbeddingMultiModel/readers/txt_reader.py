"""
Plain text file reader
"""
from pathlib import Path
from typing import Optional
import sys

sys.path.append(str(Path(__file__).parent.parent))
from core.base_reader import BaseDocumentReader


class TxtReader(BaseDocumentReader):
    """Reader for plain text files"""
    
    def can_read(self, file_path: Path) -> bool:
        """Check if file is a .txt file"""
        return file_path.suffix.lower() == '.txt'
    
    def read(self, file_path: Path) -> Optional[str]:
        """Read plain text file"""
        if not self.validate_file(file_path):
            return None
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            # Try with different encodings
            for encoding in ['latin-1', 'cp1252', 'iso-8859-1']:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        return f.read()
                except:
                    continue
            print(f"❌ Could not decode {file_path} with any encoding")
            return None
        except Exception as e:
            print(f"❌ Error reading {file_path}: {e}")
            return None
    
    def get_supported_extensions(self) -> list:
        """Get supported extensions"""
        return ['.txt']
