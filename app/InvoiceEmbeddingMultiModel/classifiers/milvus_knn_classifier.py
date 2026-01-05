"""
Milvus-based KNN Classifier
Uses Milvus vector search for fast K-nearest neighbor classification
"""
import numpy as np
from typing import List, Dict, Any, Optional
from collections import Counter
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from storage.milvus_manager import MilvusManager


class MilvusKNNClassifier:
    """
    K-Nearest Neighbor classifier using Milvus vector search

    Instead of loading all vectors into memory, this uses Milvus's
    indexed search for fast similarity lookup.
    """

    def __init__(
        self,
        milvus_manager: MilvusManager,
        collection_name: str,
        k: int = 3,
        weights: str = 'distance',
        distance_metric: str = 'cosine'
    ):
        """
        Initialize Milvus KNN Classifier

        Args:
            milvus_manager: MilvusManager instance
            collection_name: Milvus collection to search
            k: Number of neighbors
            weights: 'uniform' or 'distance'
            distance_metric: Distance metric (cosine, l2, ip)
        """
        self.milvus = milvus_manager
        self.collection_name = collection_name
        self.k = k
        self.weights = weights
        self.distance_metric = distance_metric.upper()

        # Training metadata (labels for each page_id)
        self.page_id_to_label = {}
        self.page_id_to_metadata = {}

    def fit(self, page_ids: List[int], labels: List[str], metadata: Optional[Dict] = None):
        """
        Fit classifier by storing label mappings

        Args:
            page_ids: List of page IDs in Milvus
            labels: Corresponding labels
            metadata: Optional metadata dict
        """
        self.page_id_to_label = {pid: label for pid, label in zip(page_ids, labels)}

        if metadata:
            for key, values in metadata.items():
                for pid, val in zip(page_ids, values):
                    if pid not in self.page_id_to_metadata:
                        self.page_id_to_metadata[pid] = {}
                    self.page_id_to_metadata[pid][key] = val

        print(f"   ✅ Fitted with {len(self.page_id_to_label)} training samples")

    def predict(self, query_vectors: np.ndarray) -> np.ndarray:
        """
        Predict labels for query vectors

        Args:
            query_vectors: Array of shape (n_samples, n_features)

        Returns:
            Array of predicted labels
        """
        predictions = []

        for query_vector in query_vectors:
            result = self._predict_single(query_vector)
            predictions.append(result['predicted_label'])

        return np.array(predictions)

    def predict_with_details(self, query_vectors: np.ndarray) -> List[Dict]:
        """
        Predict with full probability distributions and neighbor details

        Args:
            query_vectors: Array of shape (n_samples, n_features)

        Returns:
            List of dicts with predictions and probabilities
        """
        results = []

        for query_vector in query_vectors:
            result = self._predict_single(query_vector)
            results.append(result)

        return results

    def _predict_single(self, query_vector: np.ndarray) -> Dict:
        """
        Predict for a single query vector using Milvus search

        Args:
            query_vector: Single query vector

        Returns:
            Dict with prediction details
        """
        # Build filter to only search training set page_ids
        train_page_ids = list(self.page_id_to_label.keys())
        if len(train_page_ids) == 0:
            return {
                'predicted_label': 'unknown',
                'confidence': 0.0,
                'probabilities': {},
                'neighbors': []
            }

        # Create filter expression for training set only
        train_ids_str = ','.join([str(pid) for pid in train_page_ids])
        filter_expr = f"page_id in [{train_ids_str}]"

        # Search Milvus for K nearest neighbors (only from training set)
        search_results = self.milvus.search_vectors(
            collection_name=self.collection_name,
            query_vector=query_vector,
            top_k=self.k,
            filter_expr=filter_expr
        )

        # Extract neighbor information
        neighbors = []
        for result in search_results:
            page_id = result['page_id']
            distance = result['distance']

            # Get label for this neighbor
            label = self.page_id_to_label.get(page_id)
            if label is None:
                continue

            neighbors.append({
                'page_id': page_id,
                'label': label,
                'distance': distance,
                'metadata': self.page_id_to_metadata.get(page_id, {})
            })

        if not neighbors:
            # No valid neighbors found
            return {
                'predicted_label': 'unknown',
                'confidence': 0.0,
                'probabilities': {},
                'neighbors': []
            }

        # Calculate weighted votes
        label_weights = {}

        for neighbor in neighbors:
            label = neighbor['label']
            distance = neighbor['distance']

            if self.weights == 'distance':
                # Distance weighting (closer = higher weight)
                # For cosine similarity in Milvus, distance is already similarity (0-1)
                # Higher distance = more similar
                if self.distance_metric == 'COSINE':
                    weight = distance if distance > 0 else 0.001
                else:
                    # For L2/Euclidean, smaller distance = more similar
                    weight = 1.0 / (distance + 0.001)
            else:
                # Uniform weighting
                weight = 1.0

            label_weights[label] = label_weights.get(label, 0) + weight

        # Normalize to probabilities
        total_weight = sum(label_weights.values())
        probabilities = {
            label: weight / total_weight
            for label, weight in label_weights.items()
        }

        # Get prediction (highest probability)
        predicted_label = max(probabilities.items(), key=lambda x: x[1])[0]
        confidence = probabilities[predicted_label]

        return {
            'predicted_label': predicted_label,
            'confidence': confidence,
            'probabilities': probabilities,
            'neighbors': neighbors
        }

    def get_params(self, deep=True):
        """Get parameters (for sklearn compatibility)"""
        return {
            'k': self.k,
            'weights': self.weights,
            'distance_metric': self.distance_metric
        }

    def set_params(self, **params):
        """Set parameters (for sklearn compatibility)"""
        for key, value in params.items():
            setattr(self, key, value)
        return self
