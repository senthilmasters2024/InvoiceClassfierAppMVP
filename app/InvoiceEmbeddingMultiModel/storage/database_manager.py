"""
PostgreSQL Database Manager
"""
import psycopg2
from psycopg2.extras import RealDictCursor
from typing import Optional, Dict, Any, List
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from storage.base_storage import BaseStorage
from utils.config import Config


class DatabaseManager(BaseStorage):
    """PostgreSQL database connection and query manager"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize DatabaseManager
        
        Args:
            config: Database configuration dict. If None, uses Config.POSTGRES_CONFIG
        """
        super().__init__()
        self.config = config or Config.POSTGRES_CONFIG
        self.connection = None
        self.cursor = None
    
    def connect(self):
        """Establish connection to PostgreSQL"""
        if self.is_connected:
            return
        
        try:
            self.connection = psycopg2.connect(**self.config)
            self.cursor = self.connection.cursor(cursor_factory=RealDictCursor)
            self.is_connected = True
            print(f"✅ Connected to PostgreSQL: {self.config['database']}")
        except Exception as e:
            print(f"❌ PostgreSQL connection failed: {e}")
            raise
    
    def disconnect(self):
        """Close connection to PostgreSQL"""
        if self.cursor:
            self.cursor.close()
        if self.connection:
            self.connection.close()
        self.is_connected = False
        print("🔌 Disconnected from PostgreSQL")
    
    def test_connection(self) -> bool:
        """Test if connection is alive"""
        try:
            self.ensure_connected()
            self.cursor.execute("SELECT 1")
            return True
        except:
            return False
    
    def execute_query(self, query: str, params: tuple = None) -> List[Dict]:
        """
        Execute SELECT query and return results
        
        Args:
            query: SQL query
            params: Query parameters
        
        Returns:
            List of result dictionaries
        """
        self.ensure_connected()
        try:
            self.cursor.execute(query, params)
            return self.cursor.fetchall()
        except Exception as e:
            print(f"❌ Query execution failed: {e}")
            self.connection.rollback()
            raise
    
    def execute_update(self, query: str, params: tuple = None) -> int:
        """
        Execute INSERT/UPDATE/DELETE query
        
        Args:
            query: SQL query
            params: Query parameters
        
        Returns:
            Number of affected rows
        """
        self.ensure_connected()
        try:
            self.cursor.execute(query, params)
            self.connection.commit()
            return self.cursor.rowcount
        except Exception as e:
            print(f"❌ Update execution failed: {e}")
            self.connection.rollback()
            raise
    
    def execute_insert(self, query: str, params: tuple = None) -> int:
        """
        Execute INSERT query and return inserted ID
        
        Args:
            query: SQL query with RETURNING id
            params: Query parameters
        
        Returns:
            Inserted record ID
        """
        self.ensure_connected()
        try:
            self.cursor.execute(query, params)
            result = self.cursor.fetchone()
            self.connection.commit()
            return result['id'] if result else None
        except Exception as e:
            print(f"❌ Insert execution failed: {e}")
            self.connection.rollback()
            raise
    
    def get_table_count(self, table_name: str) -> int:
        """Get count of records in table"""
        query = f"SELECT COUNT(*) as count FROM {table_name}"
        result = self.execute_query(query)
        return result[0]['count'] if result else 0
    
    def table_exists(self, table_name: str) -> bool:
        """Check if table exists"""
        query = """
            SELECT EXISTS (
                SELECT FROM information_schema.tables 
                WHERE table_schema = 'public' 
                AND table_name = %s
            )
        """
        result = self.execute_query(query, (table_name,))
        return result[0]['exists'] if result else False
    
    def __enter__(self):
        """Context manager entry"""
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.disconnect()
