"""
Milvus Vector Database Manager
"""
from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility
from typing import Optional, Dict, Any, List
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from storage.base_storage import BaseStorage
from utils.config import Config


class MilvusManager(BaseStorage):
    """Milvus vector database connection and operations manager"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None, alias: str = "default"):
        """
        Initialize MilvusManager
        
        Args:
            config: Milvus configuration dict. If None, uses Config.MILVUS_CONFIG
            alias: Connection alias
        """
        super().__init__()
        self.config = config or Config.MILVUS_CONFIG
        self.alias = alias
        self.collections = {}
    
    def connect(self):
        """Establish connection to Milvus"""
        if self.is_connected:
            return
        
        try:
            connections.connect(
                alias=self.alias,
                host=self.config['host'],
                port=self.config['port']
            )
            self.is_connected = True
            print(f"✅ Connected to Milvus: {self.config['host']}:{self.config['port']}")
        except Exception as e:
            print(f"❌ Milvus connection failed: {e}")
            raise
    
    def disconnect(self):
        """Close connection to Milvus"""
        try:
            connections.disconnect(self.alias)
            self.is_connected = False
            print("🔌 Disconnected from Milvus")
        except:
            pass
    
    def test_connection(self) -> bool:
        """Test if connection is alive"""
        try:
            self.ensure_connected()
            utility.list_collections()
            return True
        except:
            return False
    
    def create_collection(
        self, 
        collection_name: str, 
        dimension: int,
        description: str = ""
    ) -> Collection:
        """
        Create or get existing Milvus collection
        
        Args:
            collection_name: Name of collection
            dimension: Vector dimension
            description: Collection description
        
        Returns:
            Collection object
        """
        self.ensure_connected()
        
        # Check if collection exists
        if utility.has_collection(collection_name):
            print(f"📂 Collection '{collection_name}' already exists")
            collection = Collection(collection_name)
            self.collections[collection_name] = collection
            return collection
        
        # Define schema with page_unique_id and text_percentage
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dimension),
            FieldSchema(name="page_id", dtype=DataType.INT64),
            FieldSchema(name="page_unique_id", dtype=DataType.VARCHAR, max_length=255),
            FieldSchema(name="input_format_id", dtype=DataType.INT64),
            FieldSchema(name="embedding_model_id", dtype=DataType.INT64),
            FieldSchema(name="text_percentage", dtype=DataType.FLOAT)
        ]
        
        schema = CollectionSchema(
            fields=fields,
            description=description or f"Embeddings collection for {dimension}D vectors"
        )
        
        # Create collection
        collection = Collection(
            name=collection_name,
            schema=schema,
            using=self.alias
        )
        
        print(f"✅ Created collection '{collection_name}' ({dimension}D)")
        self.collections[collection_name] = collection
        return collection
    
    def get_collection(self, collection_name: str) -> Optional[Collection]:
        """Get existing collection"""
        self.ensure_connected()
        
        if collection_name in self.collections:
            return self.collections[collection_name]
        
        if utility.has_collection(collection_name):
            collection = Collection(collection_name)
            self.collections[collection_name] = collection
            return collection
        
        return None
    
    def create_index(self, collection_name: str, field_name: str = "embedding"):
        """
        Create index on collection
        
        Args:
            collection_name: Collection name
            field_name: Field to index
        """
        collection = self.get_collection(collection_name)
        if not collection:
            raise ValueError(f"Collection '{collection_name}' not found")
        
        # IVF_FLAT index for embeddings
        index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 128}
        }
        
        collection.create_index(field_name=field_name, index_params=index_params)
        print(f"✅ Created index on '{collection_name}.{field_name}'")
    
    def insert_vectors(
        self,
        collection_name: str,
        embeddings: List[np.ndarray],
        page_ids: List[int],
        page_unique_ids: List[str],
        input_format_ids: List[int],
        embedding_model_ids: List[int],
        text_percentages: List[float]
    ) -> List[int]:
        """
        Insert vectors into collection

        Args:
            collection_name: Collection name
            embeddings: List of embedding vectors
            page_ids: List of page IDs
            page_unique_ids: List of page unique IDs
            input_format_ids: List of input format IDs
            embedding_model_ids: List of embedding model IDs
            text_percentages: List of text percentages

        Returns:
            List of inserted vector IDs
        """
        collection = self.get_collection(collection_name)
        if not collection:
            raise ValueError(f"Collection '{collection_name}' not found")

        # Convert embeddings to list format
        embedding_list = [emb.tolist() if isinstance(emb, np.ndarray) else emb
                         for emb in embeddings]

        # Insert data (order must match schema definition)
        entities = [
            embedding_list,
            page_ids,
            page_unique_ids,
            input_format_ids,
            embedding_model_ids,
            text_percentages
        ]

        result = collection.insert(entities)
        collection.flush()

        return result.primary_keys
    
    def search_vectors(
        self,
        collection_name: str,
        query_vector: np.ndarray,
        top_k: int = 5,
        filter_expr: Optional[str] = None
    ) -> List[Dict]:
        """
        Search for similar vectors
        
        Args:
            collection_name: Collection name
            query_vector: Query embedding vector
            top_k: Number of results to return
            filter_expr: Optional filter expression
        
        Returns:
            List of search results with scores
        """
        collection = self.get_collection(collection_name)
        if not collection:
            raise ValueError(f"Collection '{collection_name}' not found")
        
        # Load collection to memory
        collection.load()
        
        # Prepare query
        query_list = [query_vector.tolist() if isinstance(query_vector, np.ndarray) 
                     else query_vector]
        
        # Search parameters
        search_params = {
            "metric_type": "COSINE",
            "params": {"nprobe": 10}
        }
        
        # Execute search
        results = collection.search(
            data=query_list,
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=filter_expr,
            output_fields=["page_id", "page_unique_id", "input_format_id", "embedding_model_id", "text_percentage"]
        )
        
        # Format results
        formatted_results = []
        for hits in results:
            for hit in hits:
                formatted_results.append({
                    'milvus_id': hit.id,
                    'distance': hit.distance,
                    'page_id': hit.entity.get('page_id'),
                    'page_unique_id': hit.entity.get('page_unique_id'),
                    'input_format_id': hit.entity.get('input_format_id'),
                    'embedding_model_id': hit.entity.get('embedding_model_id'),
                    'text_percentage': hit.entity.get('text_percentage')
                })
        
        return formatted_results
    
    def delete_vectors(self, collection_name: str, ids: List[int]):
        """Delete vectors by IDs"""
        collection = self.get_collection(collection_name)
        if not collection:
            raise ValueError(f"Collection '{collection_name}' not found")
        
        expr = f"id in {ids}"
        collection.delete(expr)
        print(f"🗑️  Deleted {len(ids)} vectors from '{collection_name}'")
    
    def get_collection_stats(self, collection_name: str) -> Dict:
        """Get collection statistics"""
        collection = self.get_collection(collection_name)
        if not collection:
            return {}
        
        return {
            'name': collection_name,
            'num_entities': collection.num_entities,
            'description': collection.description
        }
    
    def list_collections(self) -> List[str]:
        """List all collections"""
        self.ensure_connected()
        return utility.list_collections()

    def get_vector_by_metadata(
        self,
        collection_name: str,
        page_id: int,
        input_format_id: int,
        embedding_model_id: int
    ) -> Optional[np.ndarray]:
        """
        Retrieve a specific vector by its metadata

        Args:
            collection_name: Collection name
            page_id: Page ID
            input_format_id: Input format ID
            embedding_model_id: Embedding model ID

        Returns:
            Embedding vector or None if not found
        """
        collection = self.get_collection(collection_name)
        if not collection:
            return None

        # Load collection
        collection.load()

        # Query for the specific vector
        expr = f"page_id == {page_id} and input_format_id == {input_format_id} and embedding_model_id == {embedding_model_id}"

        results = collection.query(
            expr=expr,
            output_fields=["embedding"],
            limit=1
        )

        if results and len(results) > 0:
            embedding = results[0].get('embedding')
            if embedding:
                return np.array(embedding)

        return None

    def __enter__(self):
        """Context manager entry"""
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.disconnect()
