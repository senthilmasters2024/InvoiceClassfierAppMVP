"""
Page Manager - Handles kbd_f_pages table operations
"""
from typing import Optional, Dict, Any, List
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from storage.database_manager import DatabaseManager


class PageManager:
    """Manages operations on kbd_f_pages table"""
    
    def __init__(self, db_manager: DatabaseManager):
        """
        Initialize PageManager
        
        Args:
            db_manager: DatabaseManager instance
        """
        self.db = db_manager
    
    def get_page_by_id(self, page_id: int) -> Optional[Dict]:
        """
        Get page by ID
        
        Args:
            page_id: Page ID
        
        Returns:
            Page record dict or None
        """
        query = """
            SELECT * FROM kbd_f_pages
            WHERE id = %s
        """
        results = self.db.execute_query(query, (page_id,))
        return results[0] if results else None
    
    def get_page_by_filename(self, filename: str) -> Optional[Dict]:
        """
        Get page by filename
        
        Args:
            filename: Filename to search
        
        Returns:
            Page record dict or None
        """
        query = """
            SELECT * FROM kbd_f_pages
            WHERE filename = %s
        """
        results = self.db.execute_query(query, (filename,))
        return results[0] if results else None
    
    def get_pages_by_document_id(self, document_id: int) -> List[Dict]:
        """
        Get all pages for a document
        
        Args:
            document_id: Document ID
        
        Returns:
            List of page records
        """
        query = """
            SELECT * FROM kbd_f_pages
            WHERE document_id = %s
            ORDER BY page_nr
        """
        return self.db.execute_query(query, (document_id,))
    
    def search_pages(
        self,
        vendor_id: Optional[int] = None,
        document_type_id: Optional[int] = None,
        year: Optional[int] = None,
        page_type: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict]:
        """
        Search pages with filters
        
        Args:
            vendor_id: Filter by vendor ID
            document_type_id: Filter by document type ID
            year: Filter by year
            page_type: Filter by page type (First/Following)
            limit: Maximum results
        
        Returns:
            List of page records
        """
        conditions = []
        params = []
        
        if vendor_id is not None:
            conditions.append("vendor_id = %s")
            params.append(vendor_id)
        
        if document_type_id is not None:
            conditions.append("document_type_id = %s")
            params.append(document_type_id)
        
        if year is not None:
            conditions.append("year = %s")
            params.append(year)
        
        if page_type is not None:
            conditions.append("page_type = %s")
            params.append(page_type)
        
        where_clause = " AND ".join(conditions) if conditions else "1=1"
        params.append(limit)
        
        query = f"""
            SELECT * FROM kbd_f_pages
            WHERE {where_clause}
            ORDER BY created_at DESC
            LIMIT %s
        """
        
        return self.db.execute_query(query, tuple(params))
    
    def get_pages_without_embeddings(
        self,
        embedding_model_id: int,
        input_format_id: int,
        limit: int = 100
    ) -> List[Dict]:
        """
        Get pages that don't have embeddings for specific model/format
        
        Args:
            embedding_model_id: Embedding model ID
            input_format_id: Input format ID
            limit: Maximum results
        
        Returns:
            List of page records without embeddings
        """
        query = """
            SELECT p.* 
            FROM kbd_f_pages p
            WHERE NOT EXISTS (
                SELECT 1 FROM page_vector_catalog pvc
                WHERE pvc.page_id = p.id
                AND pvc.embedding_model_id = %s
                AND pvc.input_format_id = %s
            )
            ORDER BY p.created_at DESC
            LIMIT %s
        """
        
        return self.db.execute_query(
            query, 
            (embedding_model_id, input_format_id, limit)
        )
    
    def get_page_count(self) -> int:
        """Get total page count"""
        return self.db.get_table_count('kbd_f_pages')
    
    def get_pages_by_stack(self, stack_id: int) -> List[Dict]:
        """Get all pages in a stack"""
        query = """
            SELECT * FROM kbd_f_pages
            WHERE stack_id = %s
            ORDER BY page_nr
        """
        return self.db.execute_query(query, (stack_id,))

    def get_page_by_unique_id_pattern(self, pattern: str) -> Optional[Dict]:
        """
        Get page by matching page_unique_id pattern

        Args:
            pattern: Pattern to search in page_unique_id

        Returns:
            Page record dict or None
        """
        query = """
            SELECT * FROM kbd_f_pages
            WHERE page_unique_id LIKE %s
            LIMIT 1
        """
        results = self.db.execute_query(query, (f'%{pattern}%',))
        return results[0] if results else None
