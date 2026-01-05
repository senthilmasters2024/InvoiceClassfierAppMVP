"""
Similarity Calculator - Calculate and store cosine similarities
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
from datetime import datetime


class SimilarityCalculator:
    """Calculate and store cosine similarities between embeddings"""

    @staticmethod
    def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two vectors

        Args:
            vec1: First embedding vector
            vec2: Second embedding vector

        Returns:
            Cosine similarity score (0 to 1)
        """
        # Normalize vectors
        vec1_norm = vec1 / np.linalg.norm(vec1)
        vec2_norm = vec2 / np.linalg.norm(vec2)

        # Calculate cosine similarity
        similarity = np.dot(vec1_norm, vec2_norm)

        return float(similarity)

    @staticmethod
    def store_percentage_similarity(
        db,
        page_id: int,
        page_unique_id: str,
        embedding_model_id: int,
        input_format_id: int,
        percentage_1: float,
        percentage_2: float,
        vector_1: np.ndarray,
        vector_2: np.ndarray
    ) -> int:
        """
        Calculate and store similarity between two text percentages for same page

        Args:
            db: DatabaseManager instance
            page_id: Page ID
            page_unique_id: Page unique ID
            embedding_model_id: Model ID
            input_format_id: Format ID
            percentage_1: First text percentage (e.g., 1.0)
            percentage_2: Second text percentage (e.g., 0.4)
            vector_1: First embedding vector
            vector_2: Second embedding vector

        Returns:
            Record ID
        """
        # Calculate similarity
        similarity = SimilarityCalculator.cosine_similarity(vector_1, vector_2)

        # Ensure percentage_1 > percentage_2 for consistency
        if percentage_1 < percentage_2:
            percentage_1, percentage_2 = percentage_2, percentage_1

        # Check if exists
        check_query = """
            SELECT id FROM embedding_percentage_similarity
            WHERE page_id = %s
            AND embedding_model_id = %s
            AND input_format_id = %s
            AND percentage_1 = %s
            AND percentage_2 = %s
        """
        existing = db.execute_query(
            check_query,
            (page_id, embedding_model_id, input_format_id, percentage_1, percentage_2)
        )

        if existing:
            # Update
            update_query = """
                UPDATE embedding_percentage_similarity
                SET cosine_similarity = %s,
                    page_unique_id = %s,
                    created_at = %s
                WHERE id = %s
                RETURNING id
            """
            return db.execute_insert(
                update_query,
                (similarity, page_unique_id, datetime.now(), existing[0]['id'])
            )
        else:
            # Insert
            insert_query = """
                INSERT INTO embedding_percentage_similarity
                (page_id, page_unique_id, embedding_model_id, input_format_id,
                 percentage_1, percentage_2, cosine_similarity)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id
            """
            return db.execute_insert(
                insert_query,
                (page_id, page_unique_id, embedding_model_id, input_format_id,
                 percentage_1, percentage_2, similarity)
            )

    @staticmethod
    def store_page_similarity(
        db,
        page_id_1: int,
        page_id_2: int,
        page_unique_id_1: str,
        page_unique_id_2: str,
        embedding_model_id: int,
        input_format_id: int,
        text_percentage: float,
        vector_1: np.ndarray,
        vector_2: np.ndarray
    ) -> int:
        """
        Calculate and store similarity between two different pages

        Args:
            db: DatabaseManager instance
            page_id_1: First page ID
            page_id_2: Second page ID
            page_unique_id_1: First page unique ID
            page_unique_id_2: Second page unique ID
            embedding_model_id: Model ID
            input_format_id: Format ID
            text_percentage: Text percentage used
            vector_1: First embedding vector
            vector_2: Second embedding vector

        Returns:
            Record ID
        """
        # Calculate similarity
        similarity = SimilarityCalculator.cosine_similarity(vector_1, vector_2)

        # Ensure page_id_1 < page_id_2 for consistency (database constraint)
        if page_id_1 > page_id_2:
            page_id_1, page_id_2 = page_id_2, page_id_1
            page_unique_id_1, page_unique_id_2 = page_unique_id_2, page_unique_id_1

        # Check if exists
        check_query = """
            SELECT id FROM embedding_page_similarity
            WHERE page_id_1 = %s
            AND page_id_2 = %s
            AND embedding_model_id = %s
            AND input_format_id = %s
            AND text_percentage = %s
        """
        existing = db.execute_query(
            check_query,
            (page_id_1, page_id_2, embedding_model_id, input_format_id, text_percentage)
        )

        if existing:
            # Update
            update_query = """
                UPDATE embedding_page_similarity
                SET cosine_similarity = %s,
                    page_unique_id_1 = %s,
                    page_unique_id_2 = %s,
                    created_at = %s
                WHERE id = %s
                RETURNING id
            """
            return db.execute_insert(
                update_query,
                (similarity, page_unique_id_1, page_unique_id_2, datetime.now(), existing[0]['id'])
            )
        else:
            # Insert
            insert_query = """
                INSERT INTO embedding_page_similarity
                (page_id_1, page_id_2, page_unique_id_1, page_unique_id_2,
                 embedding_model_id, input_format_id, text_percentage, cosine_similarity)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
            """
            return db.execute_insert(
                insert_query,
                (page_id_1, page_id_2, page_unique_id_1, page_unique_id_2,
                 embedding_model_id, input_format_id, text_percentage, similarity)
            )

    @staticmethod
    def get_percentage_similarities(
        db,
        embedding_model_id: int,
        input_format_id: int,
        percentage_1: float,
        percentage_2: float
    ) -> List[Dict]:
        """
        Get all percentage similarities for specific model and percentages

        Returns:
            List of similarity records with page info
        """
        query = """
            SELECT
                eps.*,
                p.filename,
                p.page_nr
            FROM embedding_percentage_similarity eps
            LEFT JOIN kbd_f_pages p ON eps.page_id = p.id
            WHERE eps.embedding_model_id = %s
            AND eps.input_format_id = %s
            AND eps.percentage_1 = %s
            AND eps.percentage_2 = %s
            ORDER BY eps.cosine_similarity DESC
        """
        return db.execute_query(
            query,
            (embedding_model_id, input_format_id, percentage_1, percentage_2)
        )

    @staticmethod
    def get_page_similarities(
        db,
        page_id: int,
        embedding_model_id: int,
        input_format_id: int,
        text_percentage: float,
        top_k: int = 10
    ) -> List[Dict]:
        """
        Get most similar pages to a given page

        Returns:
            List of similar pages with similarity scores
        """
        query = """
            SELECT
                eps.*,
                p1.filename as filename_1,
                p2.filename as filename_2,
                p1.page_nr as page_nr_1,
                p2.page_nr as page_nr_2
            FROM embedding_page_similarity eps
            LEFT JOIN kbd_f_pages p1 ON eps.page_id_1 = p1.id
            LEFT JOIN kbd_f_pages p2 ON eps.page_id_2 = p2.id
            WHERE (eps.page_id_1 = %s OR eps.page_id_2 = %s)
            AND eps.embedding_model_id = %s
            AND eps.input_format_id = %s
            AND eps.text_percentage = %s
            ORDER BY eps.cosine_similarity DESC
            LIMIT %s
        """
        return db.execute_query(
            query,
            (page_id, page_id, embedding_model_id, input_format_id, text_percentage, top_k)
        )
