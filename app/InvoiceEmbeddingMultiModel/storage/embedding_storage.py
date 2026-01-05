"""
Embedding Storage Manager - Main integration class
Coordinates PostgreSQL and Milvus for embedding storage and retrieval
"""
from typing import Optional, Dict, Any, List
import numpy as np
from datetime import datetime
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from storage.database_manager import DatabaseManager
from storage.milvus_manager import MilvusManager
from storage.page_manager import PageManager
from embedders.embedder_factory import EmbedderFactory
from core.base_embedder import BaseEmbedder
from utils.similarity_calculator import SimilarityCalculator


class EmbeddingStorageManager:
    """
    Manages embedding generation and storage across PostgreSQL and Milvus
    """
    
    def __init__(
        self,
        db_manager: Optional[DatabaseManager] = None,
        milvus_manager: Optional[MilvusManager] = None
    ):
        """
        Initialize EmbeddingStorageManager
        
        Args:
            db_manager: DatabaseManager instance (creates new if None)
            milvus_manager: MilvusManager instance (creates new if None)
        """
        self.db = db_manager or DatabaseManager()
        self.milvus = milvus_manager or MilvusManager()
        self.page_manager = PageManager(self.db)
        
        # Cache for embedders
        self.embedders = {}
    
    def connect(self):
        """Connect to both PostgreSQL and Milvus"""
        self.db.connect()
        self.milvus.connect()
        print("✅ Connected to PostgreSQL and Milvus")
    
    def disconnect(self):
        """Disconnect from both databases"""
        self.db.disconnect()
        self.milvus.disconnect()
    
    def get_embedder(self, model_name: str) -> BaseEmbedder:
        """
        Get or create embedder instance (cached)
        
        Args:
            model_name: Model name
        
        Returns:
            Embedder instance
        """
        if model_name not in self.embedders:
            self.embedders[model_name] = EmbedderFactory.create(model_name)
        return self.embedders[model_name]
    
    def get_or_create_input_format(
        self,
        format_name: str,
        format_extension: str,
        llm_model: Optional[str] = None,
        llm_prompt: Optional[str] = None
    ) -> int:
        """
        Get or create input format record
        
        Args:
            format_name: Format name (TXT, MD, JSON_ABC, etc.)
            format_extension: File extension
            llm_model: LLM model used (if any)
            llm_prompt: LLM prompt used (if any)
        
        Returns:
            Format ID
        """
        # Check if exists
        query = "SELECT id FROM input_formats WHERE format_name = %s"
        result = self.db.execute_query(query, (format_name,))
        
        if result:
            return result[0]['id']
        
        # Create new
        query = """
            INSERT INTO input_formats 
            (format_name, format_extension, llm_model, llm_prompt)
            VALUES (%s, %s, %s, %s)
            RETURNING id
        """
        return self.db.execute_insert(
            query,
            (format_name, format_extension, llm_model, llm_prompt)
        )
    
    def get_or_create_embedding_model(
        self,
        model_name: str,
        model_provider: str,
        embedding_dimension: int
    ) -> int:
        """
        Get or create embedding model record
        
        Args:
            model_name: Model name
            model_provider: Provider (Google, OpenAI, HuggingFace)
            embedding_dimension: Vector dimension
        
        Returns:
            Model ID
        """
        # Check if exists
        query = "SELECT id FROM embedding_models WHERE model_name = %s"
        result = self.db.execute_query(query, (model_name,))
        
        if result:
            return result[0]['id']
        
        # Create new
        query = """
            INSERT INTO embedding_models 
            (model_name, model_provider, embedding_dimension)
            VALUES (%s, %s, %s)
            RETURNING id
        """
        return self.db.execute_insert(
            query,
            (model_name, model_provider, embedding_dimension)
        )
    
    def store_embedding(
        self,
        page_id: int,
        text_content: str,
        model_name: str = "google/embeddinggemma-300m",
        input_format_name: str = "TXT",
        format_extension: str = ".txt",
        task_type: str = "retrieval_document",
        text_percentage: float = 1.0,
        parameter_set: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Generate and store embedding in both PostgreSQL and Milvus

        Args:
            page_id: Page ID from kbd_f_pages
            text_content: Text to embed
            model_name: Embedding model name
            input_format_name: Input format name
            format_extension: File extension
            task_type: Task type for embedding
            text_percentage: Percentage of text used (0.0-1.0, default 1.0=100%)
            parameter_set: Additional parameters (stored as JSONB)

        Returns:
            Dict with storage details
        """
        # 1. Get or create metadata records
        input_format_id = self.get_or_create_input_format(
            input_format_name,
            format_extension
        )
        
        # 2. Get embedder and load model
        embedder = self.get_embedder(model_name)

        # Load model first to ensure dimension is available
        embedder.load_model()
        embedding_dimension = embedder.get_dimension()

        # Determine provider
        if 'google' in model_name.lower() or 'gemma' in model_name.lower():
            provider = 'Google'
        elif 'openai' in model_name.lower():
            provider = 'OpenAI'
        elif 'sentence-transformer' in model_name.lower():
            provider = 'HuggingFace'
        else:
            provider = 'Unknown'

        embedding_model_id = self.get_or_create_embedding_model(
            model_name,
            provider,
            embedding_dimension
        )

        # 3. Get page_unique_id for traceability
        page = self.page_manager.get_page_by_id(page_id)
        page_unique_id = page.get('page_unique_id') if page else None

        # 4. Generate embedding
        embedding_vector = embedder.embed_text(text_content, task_type)

        if embedding_vector is None:
            raise ValueError("Failed to generate embedding")

        # 5. Store in Milvus
        collection_name = f"embeddings_{embedding_dimension}"

        # Create collection if doesn't exist
        if not self.milvus.get_collection(collection_name):
            self.milvus.create_collection(
                collection_name,
                embedding_dimension,
                f"Embeddings with {embedding_dimension} dimensions"
            )
            self.milvus.create_index(collection_name)

        # Insert vector with all metadata
        milvus_ids = self.milvus.insert_vectors(
            collection_name,
            [embedding_vector],
            [page_id],
            [page_unique_id or ""],  # Use empty string if None
            [input_format_id],
            [embedding_model_id],
            [text_percentage]
        )
        milvus_id = milvus_ids[0]

        # 6. Store in PostgreSQL dimension-specific table
        embedding_table = f"page_embeddings_{embedding_dimension}"

        # Check if table exists
        if not self.db.table_exists(embedding_table):
            raise ValueError(f"Table {embedding_table} does not exist")

        # Check if embedding already exists (including text_percentage)
        check_query = f"""
            SELECT id FROM {embedding_table}
            WHERE page_id = %s
            AND input_format_id = %s
            AND embedding_model_id = %s
            AND text_percentage = %s
        """
        existing = self.db.execute_query(
            check_query,
            (page_id, input_format_id, embedding_model_id, text_percentage)
        )

        if existing:
            # Update existing
            update_query = f"""
                UPDATE {embedding_table}
                SET milvus_id = %s,
                    page_unique_id = %s,
                    text_percentage = %s,
                    parameter_set = %s,
                    updated_at = %s
                WHERE id = %s
                RETURNING id
            """
            embedding_record_id = self.db.execute_insert(
                update_query,
                (milvus_id, page_unique_id, text_percentage, parameter_set, datetime.now(), existing[0]['id'])
            )
        else:
            # Insert new
            insert_query = f"""
                INSERT INTO {embedding_table}
                (page_id, page_unique_id, input_format_id, embedding_model_id, milvus_id, text_percentage, parameter_set)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id
            """
            embedding_record_id = self.db.execute_insert(
                insert_query,
                (page_id, page_unique_id, input_format_id, embedding_model_id, milvus_id, text_percentage, parameter_set)
            )

        # 7. Update page_vector_catalog
        catalog_check = """
            SELECT id FROM page_vector_catalog
            WHERE page_id = %s
            AND input_format_id = %s
            AND embedding_model_id = %s
            AND text_percentage = %s
        """
        catalog_existing = self.db.execute_query(
            catalog_check,
            (page_id, input_format_id, embedding_model_id, text_percentage)
        )

        if catalog_existing:
            # Update catalog
            catalog_update = """
                UPDATE page_vector_catalog
                SET embedding_table = %s,
                    embedding_record_id = %s,
                    milvus_collection = %s,
                    milvus_id = %s,
                    page_unique_id = %s,
                    text_percentage = %s
                WHERE id = %s
                RETURNING id
            """
            catalog_id = self.db.execute_insert(
                catalog_update,
                (embedding_table, embedding_record_id, collection_name,
                 milvus_id, page_unique_id, text_percentage, catalog_existing[0]['id'])
            )
        else:
            # Insert catalog
            catalog_insert = """
                INSERT INTO page_vector_catalog
                (page_id, page_unique_id, input_format_id, embedding_model_id,
                 embedding_table, embedding_record_id, milvus_collection, milvus_id, text_percentage)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
            """
            catalog_id = self.db.execute_insert(
                catalog_insert,
                (page_id, page_unique_id, input_format_id, embedding_model_id,
                 embedding_table, embedding_record_id, collection_name, milvus_id, text_percentage)
            )
        
        return {
            'page_id': page_id,
            'input_format_id': input_format_id,
            'embedding_model_id': embedding_model_id,
            'embedding_dimension': embedding_dimension,
            'embedding_table': embedding_table,
            'embedding_record_id': embedding_record_id,
            'milvus_collection': collection_name,
            'milvus_id': milvus_id,
            'catalog_id': catalog_id
        }
    
    def search_similar_pages(
        self,
        query_text: str,
        model_name: str = "google/embeddinggemma-300m",
        top_k: int = 5,
        input_format_id: Optional[int] = None,
        embedding_model_id: Optional[int] = None
    ) -> List[Dict]:
        """
        Search for similar pages using text query
        
        Args:
            query_text: Query text
            model_name: Model to use for query embedding
            top_k: Number of results
            input_format_id: Filter by input format
            embedding_model_id: Filter by embedding model
        
        Returns:
            List of similar pages with details
        """
        # Generate query embedding
        embedder = self.get_embedder(model_name)
        query_embedding = embedder.embed_text(query_text, "retrieval_query")
        
        if query_embedding is None:
            raise ValueError("Failed to generate query embedding")
        
        # Determine collection
        dimension = embedder.get_dimension()
        collection_name = f"embeddings_{dimension}"
        
        # Build filter expression
        filter_parts = []
        if input_format_id is not None:
            filter_parts.append(f"input_format_id == {input_format_id}")
        if embedding_model_id is not None:
            filter_parts.append(f"embedding_model_id == {embedding_model_id}")
        
        filter_expr = " and ".join(filter_parts) if filter_parts else None
        
        # Search Milvus
        milvus_results = self.milvus.search_vectors(
            collection_name,
            query_embedding,
            top_k,
            filter_expr
        )
        
        # Enrich with page details from PostgreSQL
        results = []
        for result in milvus_results:
            page = self.page_manager.get_page_by_id(result['page_id'])
            if page:
                results.append({
                    'similarity_score': result['distance'],
                    'page_id': result['page_id'],
                    'filename': page['filename'],
                    'page_unique_id': page['page_unique_id'],
                    'page_nr': page['page_nr'],
                    'document_id': page.get('document_id'),
                    'milvus_id': result['milvus_id']
                })
        
        return results
    
    def get_page_embeddings(self, page_id: int) -> List[Dict]:
        """
        Get all embeddings for a page
        
        Args:
            page_id: Page ID
        
        Returns:
            List of embedding records
        """
        query = """
            SELECT 
                pvc.id,
                pvc.embedding_table,
                pvc.milvus_collection,
                pvc.milvus_id,
                if.format_name,
                em.model_name,
                em.embedding_dimension
            FROM page_vector_catalog pvc
            JOIN input_formats if ON pvc.input_format_id = if.id
            JOIN embedding_models em ON pvc.embedding_model_id = em.id
            WHERE pvc.page_id = %s
        """
        return self.db.execute_query(query, (page_id,))

    def calculate_percentage_similarities(
        self,
        model_name: str,
        input_format_name: str = "TXT",
        percentage_1: float = 1.0,
        percentage_2: float = 0.4
    ) -> Dict[str, Any]:
        """
        Calculate and store similarities between different text percentages for all pages

        Args:
            model_name: Embedding model name
            input_format_name: Input format name
            percentage_1: First text percentage (e.g., 1.0)
            percentage_2: Second text percentage (e.g., 0.4)

        Returns:
            Statistics dict
        """
        print(f"\n🔍 Calculating percentage similarities ({percentage_1*100:.0f}% vs {percentage_2*100:.0f}%)...")

        # Get format and model IDs
        format_query = "SELECT id FROM input_formats WHERE format_name = %s"
        format_result = self.db.execute_query(format_query, (input_format_name,))
        if not format_result:
            raise ValueError(f"Format '{input_format_name}' not found")
        input_format_id = format_result[0]['id']

        model_query = "SELECT id, embedding_dimension FROM embedding_models WHERE model_name = %s"
        model_result = self.db.execute_query(model_query, (model_name,))
        if not model_result:
            raise ValueError(f"Model '{model_name}' not found")
        embedding_model_id = model_result[0]['id']
        embedding_dimension = model_result[0]['embedding_dimension']

        collection_name = f"embeddings_{embedding_dimension}"

        # Get all pages that have both percentages
        query = """
            SELECT DISTINCT pvc1.page_id, pvc1.page_unique_id
            FROM page_vector_catalog pvc1
            JOIN page_vector_catalog pvc2 ON pvc1.page_id = pvc2.page_id
            WHERE pvc1.embedding_model_id = %s
            AND pvc1.input_format_id = %s
            AND pvc1.text_percentage = %s
            AND pvc2.embedding_model_id = %s
            AND pvc2.input_format_id = %s
            AND pvc2.text_percentage = %s
        """
        pages = self.db.execute_query(
            query,
            (embedding_model_id, input_format_id, percentage_1,
             embedding_model_id, input_format_id, percentage_2)
        )

        stats = {
            'calculated': 0,
            'skipped': 0,
            'failed': 0
        }

        for page in pages:
            page_id = page['page_id']
            page_unique_id = page['page_unique_id']

            try:
                # Get both vectors from Milvus
                vector_1 = self.milvus.get_vector_by_metadata(
                    collection_name,
                    page_id,
                    input_format_id,
                    embedding_model_id
                )

                vector_2 = self.milvus.get_vector_by_metadata(
                    collection_name,
                    page_id,
                    input_format_id,
                    embedding_model_id
                )

                if vector_1 is None or vector_2 is None:
                    stats['skipped'] += 1
                    continue

                # Calculate and store similarity
                SimilarityCalculator.store_percentage_similarity(
                    self.db,
                    page_id,
                    page_unique_id,
                    embedding_model_id,
                    input_format_id,
                    percentage_1,
                    percentage_2,
                    vector_1,
                    vector_2
                )

                stats['calculated'] += 1

            except Exception as e:
                print(f"  ❌ Page {page_id}: {e}")
                stats['failed'] += 1

        print(f"   ✅ Calculated: {stats['calculated']}")
        print(f"   ⚠️  Skipped: {stats['skipped']}")
        print(f"   ❌ Failed: {stats['failed']}")

        return stats

    def calculate_page_similarities(
        self,
        model_name: str,
        input_format_name: str = "TXT",
        text_percentage: float = 1.0
    ) -> Dict[str, Any]:
        """
        Calculate and store similarities between all pairs of pages

        Args:
            model_name: Embedding model name
            input_format_name: Input format name
            text_percentage: Text percentage to use

        Returns:
            Statistics dict
        """
        print(f"\n🔍 Calculating page-to-page similarities ({text_percentage*100:.0f}% text)...")

        # Get format and model IDs
        format_query = "SELECT id FROM input_formats WHERE format_name = %s"
        format_result = self.db.execute_query(format_query, (input_format_name,))
        if not format_result:
            raise ValueError(f"Format '{input_format_name}' not found")
        input_format_id = format_result[0]['id']

        model_query = "SELECT id, embedding_dimension FROM embedding_models WHERE model_name = %s"
        model_result = self.db.execute_query(model_query, (model_name,))
        if not model_result:
            raise ValueError(f"Model '{model_name}' not found")
        embedding_model_id = model_result[0]['id']
        embedding_dimension = model_result[0]['embedding_dimension']

        collection_name = f"embeddings_{embedding_dimension}"

        # Get all pages with this embedding
        query = """
            SELECT DISTINCT page_id, page_unique_id
            FROM page_vector_catalog
            WHERE embedding_model_id = %s
            AND input_format_id = %s
            AND text_percentage = %s
            ORDER BY page_id
        """
        pages = self.db.execute_query(
            query,
            (embedding_model_id, input_format_id, text_percentage)
        )

        if len(pages) < 2:
            print(f"   ⚠️  Need at least 2 pages, found {len(pages)}")
            return {'calculated': 0, 'skipped': 0, 'failed': 0}

        # Cache vectors
        print(f"   📥 Loading {len(pages)} vectors from Milvus...")
        vectors = {}
        for page in pages:
            page_id = page['page_id']
            vector = self.milvus.get_vector_by_metadata(
                collection_name,
                page_id,
                input_format_id,
                embedding_model_id
            )
            if vector is not None:
                vectors[page_id] = vector

        # Calculate all pairwise similarities
        stats = {
            'calculated': 0,
            'skipped': 0,
            'failed': 0
        }

        total_pairs = (len(pages) * (len(pages) - 1)) // 2
        print(f"   🔄 Calculating {total_pairs} pairwise similarities...")

        for i, page1 in enumerate(pages):
            for page2 in pages[i+1:]:
                page_id_1 = page1['page_id']
                page_id_2 = page2['page_id']
                page_unique_id_1 = page1['page_unique_id']
                page_unique_id_2 = page2['page_unique_id']

                try:
                    if page_id_1 not in vectors or page_id_2 not in vectors:
                        stats['skipped'] += 1
                        continue

                    # Calculate and store similarity
                    SimilarityCalculator.store_page_similarity(
                        self.db,
                        page_id_1,
                        page_id_2,
                        page_unique_id_1,
                        page_unique_id_2,
                        embedding_model_id,
                        input_format_id,
                        text_percentage,
                        vectors[page_id_1],
                        vectors[page_id_2]
                    )

                    stats['calculated'] += 1

                except Exception as e:
                    stats['failed'] += 1

        print(f"   ✅ Calculated: {stats['calculated']}")
        print(f"   ⚠️  Skipped: {stats['skipped']}")
        print(f"   ❌ Failed: {stats['failed']}")

        return stats

    def __enter__(self):
        """Context manager entry"""
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.disconnect()
