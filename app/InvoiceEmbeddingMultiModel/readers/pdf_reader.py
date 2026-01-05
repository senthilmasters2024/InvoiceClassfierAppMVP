"""
PDF file reader with multiple library support
"""
from pathlib import Path
from typing import Optional
import sys

sys.path.append(str(Path(__file__).parent.parent))
from core.base_reader import BaseDocumentReader


class PdfReader(BaseDocumentReader):
    """Reader for PDF files"""
    
    def __init__(self, preferred_library: str = 'auto'):
        """
        Initialize PdfReader
        
        Args:
            preferred_library: Preferred PDF library ('auto', 'pypdf2', 'pdfplumber', 'pymupdf')
        """
        self.preferred_library = preferred_library
        self.available_libraries = self._detect_available_libraries()
    
    def can_read(self, file_path: Path) -> bool:
        """Check if file is a .pdf file"""
        return file_path.suffix.lower() == '.pdf'
    
    def read(self, file_path: Path) -> Optional[str]:
        """Read and extract text from PDF file"""
        if not self.validate_file(file_path):
            return None
        
        if not self.available_libraries:
            print("❌ No PDF library available. Install one of: PyPDF2, pdfplumber, pymupdf")
            return None
        
        # Try preferred library first if specified
        if self.preferred_library != 'auto' and self.preferred_library in self.available_libraries:
            text = self._read_with_library(file_path, self.preferred_library)
            if text:
                return text
        
        # Try all available libraries
        for library in self.available_libraries:
            text = self._read_with_library(file_path, library)
            if text:
                return text
        
        print(f"❌ Could not extract text from {file_path} with any library")
        return None
    
    def _detect_available_libraries(self) -> list:
        """Detect which PDF libraries are installed"""
        libraries = []
        
        try:
            import PyPDF2
            libraries.append('pypdf2')
        except ImportError:
            pass
        
        try:
            import pdfplumber
            libraries.append('pdfplumber')
        except ImportError:
            pass
        
        try:
            import fitz  # PyMuPDF
            libraries.append('pymupdf')
        except ImportError:
            pass
        
        return libraries
    
    def _read_with_library(self, file_path: Path, library: str) -> Optional[str]:
        """Read PDF using specific library"""
        try:
            if library == 'pypdf2':
                return self._read_with_pypdf2(file_path)
            elif library == 'pdfplumber':
                return self._read_with_pdfplumber(file_path)
            elif library == 'pymupdf':
                return self._read_with_pymupdf(file_path)
        except Exception as e:
            print(f"⚠️  Error reading {file_path} with {library}: {e}")
            return None
    
    def _read_with_pypdf2(self, file_path: Path) -> Optional[str]:
        """Read PDF using PyPDF2"""
        import PyPDF2
        
        with open(file_path, 'rb') as f:
            pdf_reader = PyPDF2.PdfReader(f)
            text_parts = []
            for page in pdf_reader.pages:
                text = page.extract_text()
                if text:
                    text_parts.append(text)
            return "\n".join(text_parts) if text_parts else None
    
    def _read_with_pdfplumber(self, file_path: Path) -> Optional[str]:
        """Read PDF using pdfplumber"""
        import pdfplumber
        
        with pdfplumber.open(file_path) as pdf:
            text_parts = []
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    text_parts.append(text)
            return "\n".join(text_parts) if text_parts else None
    
    def _read_with_pymupdf(self, file_path: Path) -> Optional[str]:
        """Read PDF using PyMuPDF (fitz)"""
        import fitz
        
        doc = fitz.open(file_path)
        text_parts = []
        for page in doc:
            text = page.get_text()
            if text:
                text_parts.append(text)
        doc.close()
        return "\n".join(text_parts) if text_parts else None
    
    def get_supported_extensions(self) -> list:
        """Get supported extensions"""
        return ['.pdf']
