"""
Weighted KNN Classifier with Probability Distributions

Supports multi-class classification with full probability distributions
for all classes, not just the best prediction.

Features:
- Weighted voting (by distance or rank)
- Full probability distribution output
- K-nearest neighbors tracking
- Configurable distance metrics
"""
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics.pairwise import cosine_distances, euclidean_distances, manhattan_distances


class WeightedKNNClassifier(BaseEstimator, ClassifierMixin):
    """
    K-Nearest Neighbors classifier with weighted voting and probability distributions

    Args:
        k: Number of neighbors (default: 3)
        weights: Weighting function
            - 'uniform': All neighbors weighted equally
            - 'distance': Weight by inverse distance (closer = higher weight)
            - 'rank': Weight by inverse rank (1st neighbor = 1.0, 2nd = 0.5, etc.)
            - 'gaussian': Gaussian kernel weighting
        distance_metric: Distance metric
            - 'cosine': Cosine distance (1 - cosine_similarity)
            - 'euclidean': Euclidean distance
            - 'manhattan': Manhattan distance
        epsilon: Small value to avoid division by zero (default: 1e-6)
    """

    def __init__(
        self,
        k: int = 3,
        weights: str = 'distance',
        distance_metric: str = 'cosine',
        epsilon: float = 1e-6
    ):
        self.k = k
        self.weights = weights
        self.distance_metric = distance_metric
        self.epsilon = epsilon

        # Trained data (stored after fit)
        self.X_train_ = None
        self.y_train_ = None
        self.classes_ = None
        self.n_classes_ = None

        # Metadata (optional, for traceability)
        self.train_page_ids_ = None
        self.train_filenames_ = None

    def fit(self, X: np.ndarray, y: np.ndarray, metadata: Optional[Dict] = None):
        """
        Fit the classifier with training data

        Args:
            X: Training features (n_samples, n_features)
            y: Training labels (n_samples,) - can be integers or strings
            metadata: Optional metadata dict with:
                - page_ids: List of page IDs
                - filenames: List of filenames

        Returns:
            self
        """
        self.X_train_ = np.array(X)
        self.y_train_ = np.array(y)

        # Get unique classes
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)

        # Store metadata if provided
        if metadata:
            self.train_page_ids_ = metadata.get('page_ids')
            self.train_filenames_ = metadata.get('filenames')

        return self

    def _compute_distances(self, X_test: np.ndarray) -> np.ndarray:
        """
        Compute distances between test and training samples

        Args:
            X_test: Test features (n_test_samples, n_features)

        Returns:
            Distance matrix (n_test_samples, n_train_samples)
        """
        if self.distance_metric == 'cosine':
            return cosine_distances(X_test, self.X_train_)
        elif self.distance_metric == 'euclidean':
            return euclidean_distances(X_test, self.X_train_)
        elif self.distance_metric == 'manhattan':
            return manhattan_distances(X_test, self.X_train_)
        else:
            raise ValueError(f"Unknown distance metric: {self.distance_metric}")

    def _compute_weights(self, distances: np.ndarray) -> np.ndarray:
        """
        Compute weights for neighbors based on distances

        Args:
            distances: Distances to k neighbors (n_samples, k)

        Returns:
            Weights for k neighbors (n_samples, k)
        """
        if self.weights == 'uniform':
            return np.ones_like(distances)

        elif self.weights == 'distance':
            # Inverse distance weighting: w = 1 / (distance + epsilon)
            return 1.0 / (distances + self.epsilon)

        elif self.weights == 'rank':
            # Rank-based weighting: w = 1 / rank
            # Rank 1 (closest) gets weight 1.0, rank 2 gets 0.5, rank 3 gets 0.33, etc.
            n_samples, k = distances.shape
            ranks = np.arange(1, k + 1)
            # Broadcast to shape (n_samples, k)
            return np.tile(1.0 / ranks, (n_samples, 1))

        elif self.weights == 'gaussian':
            # Gaussian kernel: w = exp(-distance^2 / (2 * sigma^2))
            # Use median distance as sigma
            sigma = np.median(distances) + self.epsilon
            return np.exp(-distances**2 / (2 * sigma**2))

        else:
            raise ValueError(f"Unknown weighting: {self.weights}")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities

        Args:
            X: Test features (n_samples, n_features)

        Returns:
            Probabilities for each class (n_samples, n_classes)
        """
        # Compute distances to all training samples
        distances = self._compute_distances(X)

        # Find k nearest neighbors for each test sample
        k_actual = min(self.k, len(self.X_train_))
        nearest_indices = np.argsort(distances, axis=1)[:, :k_actual]
        nearest_distances = np.take_along_axis(distances, nearest_indices, axis=1)

        # Compute weights
        weights = self._compute_weights(nearest_distances)

        # Get labels of k nearest neighbors
        nearest_labels = self.y_train_[nearest_indices]

        # Compute weighted probabilities for each test sample
        n_samples = X.shape[0]
        probabilities = np.zeros((n_samples, self.n_classes_))

        for i in range(n_samples):
            # Count weighted votes for each class
            class_weights = {}
            for j in range(k_actual):
                label = nearest_labels[i, j]
                weight = weights[i, j]

                if label not in class_weights:
                    class_weights[label] = 0.0
                class_weights[label] += weight

            # Normalize to probabilities
            total_weight = sum(class_weights.values())

            for class_idx, class_label in enumerate(self.classes_):
                if class_label in class_weights:
                    probabilities[i, class_idx] = class_weights[class_label] / total_weight

        return probabilities

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels

        Args:
            X: Test features (n_samples, n_features)

        Returns:
            Predicted labels (n_samples,)
        """
        probabilities = self.predict_proba(X)
        predicted_indices = np.argmax(probabilities, axis=1)
        return self.classes_[predicted_indices]

    def predict_with_details(self, X: np.ndarray) -> List[Dict]:
        """
        Predict with full details including probabilities and neighbors

        Args:
            X: Test features (n_samples, n_features)

        Returns:
            List of prediction dictionaries, one per sample:
            {
                'predicted_label': str,
                'predicted_index': int,
                'confidence': float (max probability),
                'probabilities': dict {class: probability},
                'neighbors': {
                    'indices': list,
                    'distances': list,
                    'labels': list,
                    'weights': list,
                    'page_ids': list (if available),
                    'filenames': list (if available)
                }
            }
        """
        # Compute distances to all training samples
        distances = self._compute_distances(X)

        # Find k nearest neighbors
        k_actual = min(self.k, len(self.X_train_))
        nearest_indices = np.argsort(distances, axis=1)[:, :k_actual]
        nearest_distances = np.take_along_axis(distances, nearest_indices, axis=1)

        # Compute weights
        weights = self._compute_weights(nearest_distances)

        # Get labels
        nearest_labels = self.y_train_[nearest_indices]

        # Get probabilities
        probabilities = self.predict_proba(X)
        predictions = self.predict(X)

        # Build detailed results
        results = []
        for i in range(len(X)):
            # Class probabilities as dict
            prob_dict = {
                str(self.classes_[j]): float(probabilities[i, j])
                for j in range(self.n_classes_)
            }

            # Neighbor details
            neighbor_info = {
                'indices': nearest_indices[i].tolist(),
                'distances': nearest_distances[i].tolist(),
                'labels': nearest_labels[i].tolist(),
                'weights': weights[i].tolist()
            }

            # Add page IDs and filenames if available
            if self.train_page_ids_ is not None:
                neighbor_info['page_ids'] = [
                    self.train_page_ids_[idx] for idx in nearest_indices[i]
                ]

            if self.train_filenames_ is not None:
                neighbor_info['filenames'] = [
                    self.train_filenames_[idx] for idx in nearest_indices[i]
                ]

            results.append({
                'predicted_label': predictions[i],
                'predicted_index': int(np.argmax(probabilities[i])),
                'confidence': float(np.max(probabilities[i])),
                'probabilities': prob_dict,
                'neighbors': neighbor_info
            })

        return results

    def get_params(self, deep=True):
        """Get parameters (required by sklearn)"""
        return {
            'k': self.k,
            'weights': self.weights,
            'distance_metric': self.distance_metric,
            'epsilon': self.epsilon
        }

    def set_params(self, **params):
        """Set parameters (required by sklearn)"""
        for key, value in params.items():
            setattr(self, key, value)
        return self


def convert_page_nr_to_label(page_nr: int) -> str:
    """
    Convert page_nr (position within document) to human-readable label

    Args:
        page_nr: Page number/position (0, 1, 2+, 98=trash, 99=bank_receipt)

    Returns:
        Label string
    """
    if page_nr == 0:
        return 'cover'
    elif page_nr == 1:
        return 'first'
    elif page_nr == 98:
        return 'trash'
    elif page_nr == 99:
        return 'bank_receipt'
    elif page_nr >= 2 and page_nr < 98:
        # Pages 2-97 are following pages
        return 'following'
    elif page_nr > 99:
        # Pages beyond 99 also count as following
        return 'following'
    else:
        return f'unknown_{page_nr}'


def convert_label_to_page_nr(label: str) -> Optional[int]:
    """
    Convert label to page_nr

    Args:
        label: Label string

    Returns:
        Page number or None
    """
    label_lower = label.lower().strip()

    if label_lower == 'cover':
        return 0
    elif label_lower == 'first':
        return 1
    elif label_lower == 'following':
        return 2  # Default following page
    elif label_lower == 'trash':
        return 98
    elif label_lower in ['bank_receipt', 'bank receipt', 'receipt']:
        return 99
    else:
        return None
