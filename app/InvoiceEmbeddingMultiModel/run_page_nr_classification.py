"""
Page Number Classification with Weighted KNN and Probability Distributions

Purpose:
    Classify pages using page_nr as ground truth:
    - 0 = cover letter
    - 1 = first page
    - 2-97 = following pages
    - 98 = trash
    - 99 = bank receipt

Uses weighted KNN classifier that provides full probability distributions
for all classes, not just the best prediction.

Usage:
    python run_page_nr_classification.py                      # Default (gemma model)
    python run_page_nr_classification.py --model minilm       # Specific model
    python run_page_nr_classification.py --all                # All models
    python run_page_nr_classification.py --k 5                # Custom K neighbors
    python run_page_nr_classification.py --weights distance   # Distance weighting
    python run_page_nr_classification.py --weights uniform    # Uniform weighting
"""
import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import pickle
import argparse
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from storage.embedding_storage import EmbeddingStorageManager
from storage.database_manager import DatabaseManager
from classifiers.weighted_knn_classifier import (
    WeightedKNNClassifier,
    convert_page_nr_to_label
)
from classifiers.milvus_knn_classifier import MilvusKNNClassifier


# Paths
BASE_DIR = Path(__file__).parent
DATA_TRAIN_DIR = BASE_DIR / "data" / "train"
DATA_TEST_DIR = BASE_DIR / "data" / "test"
MODELS_DIR = BASE_DIR.parent.parent / "models"
RESULTS_DIR = BASE_DIR.parent.parent / "results"

# Available models
AVAILABLE_MODELS = {
    'gemma': {
        'name': 'google/embeddinggemma-300m',
        'dimension': 768,
        'description': 'Google EmbeddingGemma'
    },
    'minilm': {
        'name': 'sentence-transformers/all-MiniLM-L6-v2',
        'dimension': 384,
        'description': 'Sentence Transformer MiniLM'
    },
    'mpnet': {
        'name': 'sentence-transformers/all-mpnet-base-v2',
        'dimension': 768,
        'description': 'Sentence Transformer MPNet'
    }
}


def get_files_from_data_folders():
    """
    Get all files from data/train and data/test folders

    Returns:
        list: List of filenames
    """
    print("\n📁 Scanning data/train and data/test folders...")

    filenames = set()

    # Scan data/train
    if DATA_TRAIN_DIR.exists():
        train_files = list(DATA_TRAIN_DIR.glob("*.txt"))
        filenames.update([f.name for f in train_files])
        print(f"   📂 data/train: {len(train_files)} files")

    # Scan data/test
    if DATA_TEST_DIR.exists():
        test_files = list(DATA_TEST_DIR.glob("*.txt"))
        filenames.update([f.name for f in test_files])
        print(f"   📂 data/test: {len(test_files)} files")

    filenames = sorted(list(filenames))
    print(f"   ✅ Total unique files: {len(filenames)}")

    return filenames


def load_page_nr_ground_truth(db: DatabaseManager, min_verification_count: int = 1, filter_filenames: list = None):
    """
    Load page_nr ground truth from kbd_f_pages using position field

    Args:
        db: DatabaseManager instance
        min_verification_count: Minimum verification count
        filter_filenames: Optional list of filenames to filter by

    Returns:
        dict: {filename: page_nr, ...}
    """
    print("\n📋 Loading page_nr ground truth (using position field)...")

    if filter_filenames:
        print(f"   🔍 Filtering for {len(filter_filenames)} specific files")
        filenames_str = "','".join(filter_filenames)
        query = f"""
            SELECT p.filename, p.position as page_nr
            FROM kbd_f_pages p
            INNER JOIN kbd_f_documents d ON p.document_id = d.id
            WHERE p.filename IN ('{filenames_str}')
              AND p.position IS NOT NULL
              AND d.verification_count >= %s
            ORDER BY p.filename
        """
    else:
        query = """
            SELECT p.filename, p.position as page_nr
            FROM kbd_f_pages p
            INNER JOIN kbd_f_documents d ON p.document_id = d.id
            WHERE p.filename IS NOT NULL
              AND p.position IS NOT NULL
              AND d.verification_count >= %s
            ORDER BY p.filename
        """

    rows = db.execute_query(query, (min_verification_count,))

    ground_truth = {row['filename']: row['page_nr'] for row in rows}

    print(f"   ✅ Loaded {len(ground_truth)} pages with page_nr")

    # Count distribution
    page_nr_counts = {}
    for page_nr in ground_truth.values():
        label = convert_page_nr_to_label(page_nr)
        page_nr_counts[label] = page_nr_counts.get(label, 0) + 1

    print(f"   📊 Distribution:")
    for label, count in sorted(page_nr_counts.items()):
        print(f"      {label:<15}: {count:>5} ({count/len(ground_truth)*100:>5.1f}%)")

    return ground_truth


def get_embeddings_from_milvus(
    storage_manager: EmbeddingStorageManager,
    model_name: str,
    ground_truth: dict,
    text_percentage: float = 1.0
):
    """Retrieve embeddings from Milvus"""
    print(f"\n🔍 Retrieving embeddings from Milvus...")
    print(f"   Model: {model_name}")
    print(f"   Text percentage: {text_percentage*100:.0f}%")

    # Get model dimension
    model_query = "SELECT embedding_dimension FROM embedding_models WHERE model_name = %s"
    model_result = storage_manager.db.execute_query(model_query, (model_name,))
    if not model_result:
        print(f"   ⚠️  Model '{model_name}' not found in database")
        return {}

    embedding_dimension = model_result[0]['embedding_dimension']
    collection_name = f"embeddings_{embedding_dimension}"

    # Get collection
    collection = storage_manager.milvus.get_collection(collection_name)
    if not collection:
        print(f"   ⚠️  Collection '{collection_name}' not found")
        return {}

    collection.load()

    # Get page_unique_id mappings for ground truth filenames ONLY
    filenames_list = list(ground_truth.keys())
    filenames_str = "','".join(filenames_list)

    mapping_query = f"""
    SELECT page_unique_id, filename
    FROM kbd_f_pages
    WHERE filename IN ('{filenames_str}')
    AND page_unique_id IS NOT NULL
    """
    mappings = storage_manager.db.execute_query(mapping_query)
    page_unique_id_to_filename = {m['page_unique_id']: m['filename'] for m in mappings}

    print(f"   🔎 Found {len(mappings)} page_unique_id mappings for our files")

    if not mappings:
        print(f"   ⚠️  No page_unique_id mappings found")
        return {}

    # Query Milvus for ONLY these specific page_unique_ids in batches
    embeddings = {}
    page_unique_ids = list(page_unique_id_to_filename.keys())

    # Process in smaller batches (avoid Milvus limits)
    batch_size = 100
    total_batches = (len(page_unique_ids) + batch_size - 1) // batch_size
    print(f"   🔄 Processing {len(page_unique_ids)} embeddings in {total_batches} batches...")

    for i in range(0, len(page_unique_ids), batch_size):
        batch = page_unique_ids[i:i + batch_size]
        batch_quoted = ["'" + str(pid) + "'" for pid in batch]
        batch_str = ','.join(batch_quoted)

        filter_expr = f"page_unique_id in [{batch_str}] and text_percentage == {text_percentage}"

        try:
            results = collection.query(
                expr=filter_expr,
                output_fields=["page_unique_id", "embedding"],
                limit=batch_size + 10
            )

            for result in results:
                page_unique_id = result.get('page_unique_id')
                embedding = result.get('embedding')

                if page_unique_id and embedding:
                    filename = page_unique_id_to_filename.get(page_unique_id)
                    if filename:
                        embeddings[filename] = np.array(embedding)
        except Exception as e:
            print(f"   ⚠️  Error querying batch {i//batch_size + 1}: {e}")

    print(f"   ✅ Retrieved {len(embeddings)} embeddings")
    return embeddings


def get_page_details_from_db(db: DatabaseManager, page_nrs: list) -> dict:
    """
    Get page details (doc_id, page_unique_id, position) for page IDs

    Args:
        db: DatabaseManager instance
        page_nrs: List of page IDs to look up

    Returns:
        dict: {page_id: {'doc_id': X, 'page_unique_id': Y, 'position': Z}}
    """
    if not page_nrs:
        return {}

    # Convert to unique set for query
    unique_page_nrs = list(set(page_nrs))
    page_nrs_str = ','.join([str(p) for p in unique_page_nrs])

    query = f"""
        SELECT p.id as page_id, p.document_id as doc_id, p.page_unique_id, p.position
        FROM kbd_f_pages p
        WHERE p.id IN ({page_nrs_str})
    """

    results = db.execute_query(query)

    return {
        row['page_id']: {
            'doc_id': row['doc_id'],
            'page_unique_id': row['page_unique_id'],
            'position': row['position']
        }
        for row in results
    }


def format_page_identifier(doc_id, page_unique_id, position):
    """Format page identifier as 'page [doc_id, page_unique_id, position]'"""
    return f"page [{doc_id}, {page_unique_id}, {position}]"


def prepare_training_data(embeddings: dict, ground_truth: dict):
    """Prepare training data"""
    print("\n🔧 Preparing training data...")

    X = []
    y = []
    filenames = []
    page_ids = []

    matched = 0
    unmatched = 0

    for filename, page_nr in ground_truth.items():
        if filename in embeddings:
            X.append(embeddings[filename])
            y.append(convert_page_nr_to_label(page_nr))
            filenames.append(filename)
            page_ids.append(page_nr)  # Store original page_nr
            matched += 1
        else:
            unmatched += 1

    X = np.array(X)
    y = np.array(y)

    print(f"   ✅ Matched {matched} samples")
    if unmatched > 0:
        print(f"   ⚠️  Unmatched {unmatched} samples")

    if len(X) > 0:
        print(f"   📊 Feature matrix: {X.shape}")

        # Count classes
        unique, counts = np.unique(y, return_counts=True)
        print(f"   📊 Class distribution:")
        for label, count in zip(unique, counts):
            print(f"      {label:<15}: {count:>5} ({count/len(y)*100:>5.1f}%)")

    return X, y, filenames, page_ids


def get_page_mappings_for_milvus(
    db: DatabaseManager,
    ground_truth: dict,
    model_name: str,
    input_format_name: str = "TXT",
    text_percentage: float = 1.0
):
    """
    Get page_id to label mappings for Milvus-based classification

    Args:
        db: DatabaseManager instance
        ground_truth: Dict of {filename: page_nr}
        model_name: Embedding model name
        input_format_name: Input format name
        text_percentage: Text percentage

    Returns:
        Tuple of (page_ids, labels, filenames, page_nrs, embedding_dimension)
    """
    print("\n🔍 Getting page mappings for Milvus search...")

    # Get model and format IDs
    format_query = "SELECT id FROM input_formats WHERE format_name = %s"
    format_result = db.execute_query(format_query, (input_format_name,))
    if not format_result:
        print(f"   ⚠️  Format '{input_format_name}' not found")
        return None, None, None, None, None
    input_format_id = format_result[0]['id']

    model_query = "SELECT id, embedding_dimension FROM embedding_models WHERE model_name = %s"
    model_result = db.execute_query(model_query, (model_name,))
    if not model_result:
        print(f"   ⚠️  Model '{model_name}' not found")
        return None, None, None, None, None
    embedding_model_id = model_result[0]['id']
    embedding_dimension = model_result[0]['embedding_dimension']

    # Get page_ids for our filenames
    filenames_list = list(ground_truth.keys())
    filenames_str = "','".join(filenames_list)

    query = f"""
        SELECT p.id as page_id, p.filename, p.page_unique_id
        FROM kbd_f_pages p
        WHERE p.filename IN ('{filenames_str}')
        AND EXISTS (
            SELECT 1 FROM page_vector_catalog pvc
            WHERE pvc.page_id = p.id
            AND pvc.embedding_model_id = %s
            AND pvc.input_format_id = %s
            AND pvc.text_percentage = %s
        )
    """
    results = db.execute_query(query, (embedding_model_id, input_format_id, text_percentage))

    page_ids = []
    labels = []
    filenames = []
    page_nrs = []

    for row in results:
        filename = row['filename']
        if filename in ground_truth:
            page_ids.append(row['page_id'])
            page_nr = ground_truth[filename]
            labels.append(convert_page_nr_to_label(page_nr))
            filenames.append(filename)
            page_nrs.append(page_nr)

    print(f"   ✅ Found {len(page_ids)} pages with embeddings in Milvus")

    if len(page_ids) > 0:
        # Count classes
        unique, counts = np.unique(labels, return_counts=True)
        print(f"   📊 Class distribution:")
        for label, count in zip(unique, counts):
            print(f"      {label:<15}: {count:>5} ({count/len(labels)*100:>5.1f}%)")

    return page_ids, labels, filenames, page_nrs, embedding_dimension


def train_and_evaluate(
    X, y, filenames, page_ids,
    db: DatabaseManager,
    k_neighbors=3,
    weight_function='distance',
    distance_metric='cosine'
):
    """Train weighted KNN and evaluate with probabilities"""
    print(f"\n🤖 Training Weighted KNN Classifier...")
    print(f"   K neighbors: {k_neighbors}")
    print(f"   Weight function: {weight_function}")
    print(f"   Distance metric: {distance_metric}")

    # Split data (stratified by class)
    X_train, X_test, y_train, y_test, train_files, test_files, train_ids, test_ids = train_test_split(
        X, y, filenames, page_ids,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"   📊 Train set: {len(X_train)} samples")
    print(f"   📊 Test set: {len(X_test)} samples")

    # Get page details for all page IDs (for formatting neighbor IDs later)
    print(f"   📋 Fetching page details from database...")
    all_page_ids = list(set(list(train_ids) + list(test_ids)))
    page_details = get_page_details_from_db(db, all_page_ids)

    # Train model with metadata
    model = WeightedKNNClassifier(
        k=k_neighbors,
        weights=weight_function,
        distance_metric=distance_metric
    )

    model.fit(X_train, y_train, metadata={
        'page_ids': train_ids,
        'filenames': train_files
    })

    print(f"   ✅ Model trained!")

    # Cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=min(5, len(np.unique(y_train))))
    print(f"\n📊 Cross-validation:")
    print(f"   Mean accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    # Test set predictions WITH full details
    print(f"\n📊 Generating predictions with probability distributions...")
    test_predictions_detailed = model.predict_with_details(X_test)
    train_predictions_detailed = model.predict_with_details(X_train)

    # Extract predictions and probabilities
    y_test_pred = np.array([p['predicted_label'] for p in test_predictions_detailed])
    y_train_pred = np.array([p['predicted_label'] for p in train_predictions_detailed])

    # Calculate metrics
    test_accuracy = np.mean(y_test == y_test_pred)
    weighted_f1 = f1_score(y_test, y_test_pred, average='weighted')
    macro_f1 = f1_score(y_test, y_test_pred, average='macro')

    print(f"\n📊 Test Set Results:")
    print(f"   Accuracy: {test_accuracy:.4f}")
    print(f"   Weighted F1: {weighted_f1:.4f}")
    print(f"   Macro F1: {macro_f1:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_test_pred, labels=model.classes_)
    print(f"\n   Confusion Matrix:")
    print(f"   Labels: {', '.join(model.classes_)}")
    print(cm)

    # Classification report (handle case where not all classes are in test set)
    try:
        clf_report = classification_report(
            y_test, y_test_pred,
            labels=model.classes_,
            target_names=model.classes_,
            digits=4,
            output_dict=True,
            zero_division=0
        )
    except Exception as e:
        print(f"   ⚠️  Classification report error: {e}")
        # Generate report without target names
        clf_report = classification_report(
            y_test, y_test_pred,
            digits=4,
            output_dict=True,
            zero_division=0
        )

    # Helper function to format neighbor page IDs
    def format_neighbor_page_ids(prediction):
        if 'page_ids' not in prediction['neighbors']:
            return None
        neighbor_ids = []
        for page_id in prediction['neighbors']['page_ids']:
            details = page_details.get(page_id, {})
            doc_id = details.get('doc_id', 'unknown')
            page_unique_id = details.get('page_unique_id', 'unknown')
            position = details.get('position', 'unknown')
            neighbor_ids.append(format_page_identifier(doc_id, page_unique_id, position))
        return json.dumps(neighbor_ids)

    # Build results dataframes WITH probabilities
    train_df = pd.DataFrame({
        'filename': train_files,
        'page_id': train_ids,
        'actual': y_train,
        'predicted': y_train_pred,
        'correct': y_train == y_train_pred,
        'split_type': 'train',
        'confidence': [p['confidence'] for p in train_predictions_detailed],
        'class_probabilities': [json.dumps(p['probabilities']) for p in train_predictions_detailed],
        'k_neighbors_used': [k_neighbors] * len(train_files),
        'neighbor_page_ids': [format_neighbor_page_ids(p) for p in train_predictions_detailed],
        'neighbor_distances': [json.dumps(p['neighbors']['distances']) for p in train_predictions_detailed],
        'neighbor_labels': [json.dumps(p['neighbors']['labels']) for p in train_predictions_detailed],
        'neighbor_weights': [json.dumps(p['neighbors']['weights']) for p in train_predictions_detailed]
    })

    test_df = pd.DataFrame({
        'filename': test_files,
        'page_id': test_ids,
        'actual': y_test,
        'predicted': y_test_pred,
        'correct': y_test == y_test_pred,
        'split_type': 'test',
        'confidence': [p['confidence'] for p in test_predictions_detailed],
        'class_probabilities': [json.dumps(p['probabilities']) for p in test_predictions_detailed],
        'k_neighbors_used': [k_neighbors] * len(test_files),
        'neighbor_page_ids': [format_neighbor_page_ids(p) for p in test_predictions_detailed],
        'neighbor_distances': [json.dumps(p['neighbors']['distances']) for p in test_predictions_detailed],
        'neighbor_labels': [json.dumps(p['neighbors']['labels']) for p in test_predictions_detailed],
        'neighbor_weights': [json.dumps(p['neighbors']['weights']) for p in test_predictions_detailed]
    })

    results_df = pd.concat([train_df, test_df], ignore_index=True)

    # Class distribution
    unique_train, counts_train = np.unique(y_train, return_counts=True)
    class_distribution = {str(label): int(count) for label, count in zip(unique_train, counts_train)}

    return model, results_df, {
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'test_accuracy': test_accuracy,
        'weighted_f1': weighted_f1,
        'macro_f1': macro_f1,
        'n_train': len(X_train),
        'n_test': len(X_test),
        'n_classes': len(model.classes_),
        'confusion_matrix': cm.tolist(),
        'classification_report': clf_report,
        'class_distribution': class_distribution
    }


def train_and_evaluate_milvus(
    storage_manager: EmbeddingStorageManager,
    collection_name: str,
    page_ids, labels, filenames, page_nrs,
    k_neighbors=3,
    weight_function='distance',
    distance_metric='cosine'
):
    """
    Train and evaluate using Milvus vector search

    Args:
        storage_manager: EmbeddingStorageManager with Milvus connection
        collection_name: Milvus collection name
        page_ids: List of page IDs
        labels: List of labels
        filenames: List of filenames
        page_nrs: List of page numbers
        k_neighbors: Number of neighbors
        weight_function: 'uniform' or 'distance'
        distance_metric: Distance metric

    Returns:
        Tuple of (model, results_df, metrics)
    """
    print(f"\n🤖 Training Milvus KNN Classifier...")
    print(f"   K neighbors: {k_neighbors}")
    print(f"   Weight function: {weight_function}")
    print(f"   Distance metric: {distance_metric}")
    print(f"   Using Milvus vector search (no memory loading!)")

    # Convert to numpy arrays
    page_ids = np.array(page_ids)
    labels = np.array(labels)
    filenames = np.array(filenames)
    page_nrs = np.array(page_nrs)

    # Check if stratification is possible
    unique, counts = np.unique(labels, return_counts=True)
    can_stratify = all(count >= 2 for count in counts)

    if can_stratify:
        print(f"   ℹ️  Using stratified split")
        stratify_param = labels
    else:
        print(f"   ⚠️  Some classes have only 1 sample - using random split")
        stratify_param = None

    # Split data (just IDs and labels, no vectors!)
    page_ids_train, page_ids_test, y_train, y_test, train_files, test_files, train_page_nrs, test_page_nrs = train_test_split(
        page_ids, labels, filenames, page_nrs,
        test_size=0.2,
        random_state=42,
        stratify=stratify_param
    )

    print(f"   📊 Train set: {len(page_ids_train)} samples")
    print(f"   📊 Test set: {len(page_ids_test)} samples")

    # Get page details for formatting neighbor IDs
    print(f"   📋 Fetching page details from database...")
    all_page_ids = list(set(list(page_ids_train) + list(page_ids_test)))
    page_details = get_page_details_from_db(storage_manager.db, all_page_ids)

    # Create Milvus KNN classifier
    model = MilvusKNNClassifier(
        milvus_manager=storage_manager.milvus,
        collection_name=collection_name,
        k=k_neighbors,
        weights=weight_function,
        distance_metric=distance_metric
    )

    # Fit model (just stores mappings)
    model.fit(
        page_ids=page_ids_train.tolist(),
        labels=y_train.tolist(),
        metadata={
            'page_nrs': train_page_nrs.tolist(),
            'filenames': train_files.tolist()
        }
    )

    print(f"   ✅ Model trained!")

    # Get test vectors from Milvus for evaluation
    print(f"\n📊 Retrieving test vectors from Milvus...")
    collection = storage_manager.milvus.get_collection(collection_name)
    collection.load()

    test_vectors = []
    test_vector_page_ids = []

    for page_id in page_ids_test:
        # Query Milvus for this specific page_id's vector
        results = collection.query(
            expr=f"page_id == {page_id}",
            output_fields=["embedding"],
            limit=1
        )
        if results and 'embedding' in results[0]:
            test_vectors.append(np.array(results[0]['embedding']))
            test_vector_page_ids.append(page_id)

    test_vectors = np.array(test_vectors)
    print(f"   ✅ Retrieved {len(test_vectors)} test vectors")

    # Generate predictions with Milvus search
    print(f"\n📊 Generating predictions using Milvus search...")
    test_predictions_detailed = model.predict_with_details(test_vectors)

    # Extract predictions
    y_test_pred = np.array([p['predicted_label'] for p in test_predictions_detailed])

    # Calculate metrics
    test_accuracy = np.mean(y_test_pred == y_test)
    weighted_f1 = f1_score(y_test, y_test_pred, average='weighted', zero_division=0)
    macro_f1 = f1_score(y_test, y_test_pred, average='macro', zero_division=0)

    print(f"\n📊 Test Set Results:")
    print(f"   Accuracy: {test_accuracy:.4f}")
    print(f"   Weighted F1: {weighted_f1:.4f}")
    print(f"   Macro F1: {macro_f1:.4f}")

    # Confusion matrix
    unique_labels = sorted(set(y_train) | set(y_test))
    cm = confusion_matrix(y_test, y_test_pred, labels=unique_labels)
    print(f"\n   Confusion Matrix:")
    print(f"   Labels: {', '.join(unique_labels)}")
    print(cm)

    # Classification report
    clf_report = classification_report(y_test, y_test_pred, zero_division=0)

    # Build results dataframe (match traditional format)
    results_data = []
    for i, pred_detail in enumerate(test_predictions_detailed):
        # Extract neighbor info and format with page details
        neighbor_page_ids = [n['page_id'] for n in pred_detail['neighbors']]
        neighbor_distances = [n['distance'] for n in pred_detail['neighbors']]
        neighbor_labels = [n['label'] for n in pred_detail['neighbors']]

        # Format neighbor page IDs as "page [doc_id, page_unique_id, position]"
        formatted_neighbor_ids = []
        for page_id in neighbor_page_ids:
            details = page_details.get(page_id, {})
            doc_id = details.get('doc_id', 'unknown')
            page_unique_id = details.get('page_unique_id', 'unknown')
            position = details.get('position', 'unknown')
            formatted_neighbor_ids.append(format_page_identifier(doc_id, page_unique_id, position))

        # Calculate weights (for cosine, distance IS the weight)
        neighbor_weights = neighbor_distances if weight_function == 'distance' else [1.0] * len(neighbor_distances)

        results_data.append({
            'filename': test_files[i],
            'actual': y_test[i],
            'predicted': pred_detail['predicted_label'],
            'confidence': pred_detail['confidence'],
            'correct': y_test[i] == pred_detail['predicted_label'],
            'split_type': 'test',
            'class_probabilities': json.dumps(pred_detail['probabilities']),
            'k_neighbors_used': len(pred_detail['neighbors']),
            'neighbor_page_ids': json.dumps(formatted_neighbor_ids),
            'neighbor_distances': json.dumps(neighbor_distances),
            'neighbor_labels': json.dumps(neighbor_labels),
            'neighbor_weights': json.dumps(neighbor_weights),
            'page_nr': test_page_nrs[i]
        })

    results_df = pd.DataFrame(results_data)

    # Show low confidence predictions
    low_conf = results_df[results_df['confidence'] < 0.75]
    if len(low_conf) > 0:
        print(f"\n⚠️  Low confidence predictions ({len(low_conf)}, confidence < 0.75):")
        for _, row in low_conf.head(5).iterrows():
            probs = json.loads(row['class_probabilities'])
            probs_str = ', '.join([f"{k}={v:.3f}" for k, v in sorted(probs.items(), key=lambda x: -x[1])])
            print(f"   {row['filename']}: actual={row['actual']}, predicted={row['predicted']}")
            print(f"      Probabilities: {probs_str}")

    # Class distribution
    unique_train, counts_train = np.unique(y_train, return_counts=True)
    class_distribution = {str(label): int(count) for label, count in zip(unique_train, counts_train)}

    return model, results_df, {
        'cv_mean': 0.0,  # Not applicable for Milvus approach
        'cv_std': 0.0,
        'test_accuracy': test_accuracy,
        'weighted_f1': weighted_f1,
        'macro_f1': macro_f1,
        'n_train': len(page_ids_train),
        'n_test': len(page_ids_test),
        'n_classes': len(unique_labels),
        'confusion_matrix': cm.tolist(),
        'classification_report': clf_report,
        'class_distribution': class_distribution
    }


def store_experiment_in_database(db: DatabaseManager, experiment_data: dict, predictions_df: pd.DataFrame):
    """Store experiment and predictions with probabilities"""
    print(f"\n💾 Storing experiment results...")

    # Get page_id mappings
    filename_to_page = {}
    if len(predictions_df) > 0:
        filenames_str = "','".join(predictions_df['filename'].unique())
        mapping_query = f"""
        SELECT filename, id as page_id, page_unique_id
        FROM kbd_f_pages
        WHERE filename IN ('{filenames_str}')
        """
        mappings = db.execute_query(mapping_query)
        filename_to_page = {
            m['filename']: {'page_id': m['page_id'], 'page_unique_id': m['page_unique_id']}
            for m in mappings
        }

    # Insert experiment
    insert_exp = """
    INSERT INTO ff_experiments (
        experiment_name, model_key, model_name, embedding_dimension,
        text_percentage, k_neighbors, n_samples, n_train_samples, n_test_samples,
        cv_mean_accuracy, cv_std_accuracy, test_accuracy,
        weighted_f1_score, macro_f1_score, n_classes,
        confusion_matrix, classification_report, class_distribution,
        weight_function, distance_metric, notes
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    RETURNING id
    """

    experiment_id = db.execute_insert(insert_exp, (
        experiment_data['experiment_name'],
        experiment_data['model_key'],
        experiment_data['model_name'],
        int(experiment_data['dimension']),
        float(experiment_data['text_percentage']),
        int(experiment_data['k_neighbors']),
        int(experiment_data['n_samples']),
        int(experiment_data['n_train']),
        int(experiment_data['n_test']),
        float(experiment_data['cv_mean']),
        float(experiment_data['cv_std']),
        float(experiment_data['test_accuracy']),
        float(experiment_data['weighted_f1']),
        float(experiment_data['macro_f1']),
        int(experiment_data['n_classes']),
        json.dumps(experiment_data['confusion_matrix']),
        json.dumps(experiment_data['classification_report']),
        json.dumps(experiment_data['class_distribution']),
        experiment_data.get('weight_function', 'distance'),
        experiment_data.get('distance_metric', 'cosine'),
        experiment_data.get('notes')
    ))

    print(f"   ✅ Experiment ID: {experiment_id}")

    # Insert predictions WITH probabilities
    print(f"   💾 Storing {len(predictions_df)} predictions with probabilities...")

    for _, row in predictions_df.iterrows():
        page_info = filename_to_page.get(row['filename'], {})
        page_id = page_info.get('page_id')
        page_unique_id = page_info.get('page_unique_id')

        insert_pred = """
        INSERT INTO ff_predictions (
            experiment_id, filename, page_id, page_unique_id,
            actual_label, predicted_label, is_correct, split_type,
            prediction_confidence, class_probabilities,
            k_neighbors_used, neighbor_page_ids, neighbor_distances,
            neighbor_labels, neighbor_weights
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """

        db.execute_update(insert_pred, (
            experiment_id,
            row['filename'],
            page_id,
            page_unique_id,
            row['actual'],
            row['predicted'],
            row['correct'],
            row['split_type'],
            float(row['confidence']),
            row['class_probabilities'],  # Already JSON string
            int(row['k_neighbors_used']),
            row['neighbor_page_ids'],  # Already JSON string
            row['neighbor_distances'],  # Already JSON string
            row['neighbor_labels'],  # Already JSON string
            row['neighbor_weights']  # Already JSON string
        ))

    print(f"   ✅ All predictions stored with probability distributions!")

    return experiment_id


def run_experiment_for_model(
    model_key: str,
    storage_manager: EmbeddingStorageManager,
    ground_truth: dict,
    k_neighbors: int = 3,
    weight_function: str = 'distance',
    distance_metric: str = 'cosine',
    text_percentage: float = 1.0,
    use_milvus: bool = False
):
    """Run page_nr classification experiment for a model"""
    model_info = AVAILABLE_MODELS[model_key]
    model_name = model_info['name']

    print("\n" + "=" * 70)
    print(f"PAGE_NR CLASSIFICATION: {model_key.upper()}")
    print(f"Model: {model_name}")
    print(f"Dimension: {model_info['dimension']}")
    print(f"Weight function: {weight_function}")
    if use_milvus:
        print(f"Search method: Milvus vector search")
    else:
        print(f"Search method: In-memory sklearn KNN")
    print("=" * 70)

    try:
        if use_milvus:
            # Milvus search approach - just get page mappings
            page_ids, labels, filenames, page_nrs, embedding_dimension = get_page_mappings_for_milvus(
                storage_manager.db,
                ground_truth,
                model_name,
                text_percentage=text_percentage
            )

            if page_ids is None or len(page_ids) == 0:
                print(f"\n⚠️  No page mappings found - skipping")
                return None

            collection_name = f"embeddings_{embedding_dimension}"

            # Train and evaluate with Milvus search
            model, results_df, metrics = train_and_evaluate_milvus(
                storage_manager,
                collection_name,
                page_ids, labels, filenames, page_nrs,
                k_neighbors=k_neighbors,
                weight_function=weight_function,
                distance_metric=distance_metric
            )
        else:
            # Traditional approach - load all embeddings into memory
            embeddings = get_embeddings_from_milvus(storage_manager, model_name, ground_truth, text_percentage)

            if len(embeddings) == 0:
                print(f"\n⚠️  No embeddings found - skipping")
                return None

            # Prepare data
            X, y, filenames, page_ids = prepare_training_data(embeddings, ground_truth)

            if len(X) == 0:
                print(f"\n⚠️  No training data available - skipping")
                return None

            # Train and evaluate
            model, results_df, metrics = train_and_evaluate(
                X, y, filenames, page_ids,
                db=storage_manager.db,
                k_neighbors=k_neighbors,
                weight_function=weight_function,
                distance_metric=distance_metric
            )

        # Save model and results
        model_output = MODELS_DIR / f"page_nr_knn_{model_key}_{weight_function}.pkl"
        results_output = RESULTS_DIR / f"page_nr_results_{model_key}_{weight_function}.csv"

        model_output.parent.mkdir(parents=True, exist_ok=True)
        results_output.parent.mkdir(parents=True, exist_ok=True)

        with open(model_output, 'wb') as f:
            pickle.dump(model, f)

        results_df.to_csv(results_output, index=False)

        # Store in database
        n_samples = metrics['n_train'] + metrics['n_test']
        experiment_data = {
            'experiment_name': f"PageNR_{model_key}_{weight_function}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'model_key': model_key,
            'model_name': model_name,
            'dimension': model_info['dimension'],
            'text_percentage': text_percentage,
            'k_neighbors': k_neighbors,
            'weight_function': weight_function,
            'distance_metric': distance_metric,
            'n_samples': n_samples,
            'n_train': metrics['n_train'],
            'n_test': metrics['n_test'],
            'n_classes': metrics['n_classes'],
            'cv_mean': metrics['cv_mean'],
            'cv_std': metrics['cv_std'],
            'test_accuracy': metrics['test_accuracy'],
            'weighted_f1': metrics['weighted_f1'],
            'macro_f1': metrics['macro_f1'],
            'confusion_matrix': metrics['confusion_matrix'],
            'classification_report': metrics['classification_report'],
            'class_distribution': metrics['class_distribution'],
            'notes': f"Page number classification (0=cover, 1=first, 2-97=following, 98=trash, 99=bank_receipt) using {model_info['description']}"
        }

        experiment_id = store_experiment_in_database(storage_manager.db, experiment_data, results_df)

        print(f"\n💾 Saved:")
        print(f"   Database: Experiment ID {experiment_id}")
        print(f"   Model: {model_output}")
        print(f"   CSV: {results_output}")

        # Show low-confidence predictions
        low_conf = results_df[results_df['confidence'] < 0.75]
        if len(low_conf) > 0:
            print(f"\n⚠️  Low confidence predictions ({len(low_conf)}, confidence < 0.75):")
            for _, row in low_conf.head(5).iterrows():
                probs = json.loads(row['class_probabilities'])
                top_3 = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:3]
                print(f"   {row['filename']}: actual={row['actual']}, predicted={row['predicted']}")
                print(f"      Probabilities: {', '.join([f'{k}={v:.3f}' for k, v in top_3])}")

        return {
            **experiment_data,
            'experiment_id': experiment_id
        }

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    """Main workflow"""
    parser = argparse.ArgumentParser(
        description='Page number classification with weighted KNN',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--model', type=str, help='Model: gemma, minilm, mpnet')
    parser.add_argument('--all', action='store_true', help='Run all models')
    parser.add_argument('--k', type=int, default=3, help='K neighbors (default: 3)')
    parser.add_argument('--weights', type=str, default='distance',
                        choices=['uniform', 'distance', 'rank', 'gaussian'],
                        help='Weight function (default: distance)')
    parser.add_argument('--distance', type=str, default='cosine',
                        choices=['cosine', 'euclidean', 'manhattan'],
                        help='Distance metric (default: cosine)')
    parser.add_argument('--min-verification', type=int, default=1,
                        help='Minimum verification count (default: 1)')
    parser.add_argument('--use-milvus', action='store_true',
                        help='Use Milvus vector search instead of loading all vectors')
    args = parser.parse_args()

    print("=" * 70)
    print("PAGE NUMBER CLASSIFICATION")
    print("Weighted KNN with Probability Distributions")
    print("Processing files from: data/train and data/test")
    print("=" * 70)

    try:
        # Get files from data folders
        data_filenames = get_files_from_data_folders()

        if not data_filenames:
            print(f"\n⚠️  No files found in data/train or data/test folders")
            print(f"\n💡 Add files to:")
            print(f"   - {DATA_TRAIN_DIR}")
            print(f"   - {DATA_TEST_DIR}")
            return

        # Connect to databases
        storage_manager = EmbeddingStorageManager()
        storage_manager.connect()

        # Load ground truth for these specific files
        ground_truth = load_page_nr_ground_truth(
            storage_manager.db,
            min_verification_count=args.min_verification,
            filter_filenames=data_filenames
        )

        # Select models
        if args.all:
            selected_models = list(AVAILABLE_MODELS.keys())
        elif args.model:
            if args.model not in AVAILABLE_MODELS:
                print(f"\n❌ Unknown model: {args.model}")
                return
            selected_models = [args.model]
        else:
            selected_models = ['gemma']

        print(f"\n🤖 Selected models: {', '.join([m.upper() for m in selected_models])}")

        # Run experiments
        all_results = []

        for model_key in selected_models:
            result = run_experiment_for_model(
                model_key,
                storage_manager,
                ground_truth,
                k_neighbors=args.k,
                weight_function=args.weights,
                distance_metric=args.distance,
                use_milvus=args.use_milvus
            )
            if result:
                all_results.append(result)

        # Compare results
        if len(all_results) > 1:
            print("\n" + "=" * 70)
            print("MODEL COMPARISON")
            print("=" * 70)

            print(f"\n{'Model':<10} {'Dim':<6} {'Samples':<10} {'Acc':<8} {'W-F1':<8} {'M-F1':<8}")
            print("-" * 70)
            for res in sorted(all_results, key=lambda x: x['test_accuracy'], reverse=True):
                print(f"{res['model_key']:<10} {res['dimension']:<6} {res['n_samples']:<10} "
                      f"{res['test_accuracy']:.4f}   {res['weighted_f1']:.4f}   {res['macro_f1']:.4f}")

        storage_manager.disconnect()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
