"""
First/Following Page Classification Experiment - Multi-Model Support

Purpose:
    Verify that embeddings can correctly distinguish First vs Following pages
    using the page_type ground truth from kbd_f_pages table.

Ground Truth:
    - Loads from PostgreSQL kbd_f_pages.page_type column
    - 'N' (New) → First page of invoice
    - 'F' (Following) → Following page of4 invoice
    - Only includes verified documents (verification_count >= 1)

Process:
    1. Load ground truth labels from database (page_type: N/F)
    2. Retrieve embeddings from Milvus/PostgreSQL
    3. Train KNN classifier on embeddings
    4. Evaluate how well embeddings capture First/Following distinction
    5. Store results in ff_experiments and ff_predictions tables

This validates that the embedding approach correctly identifies document splits.
"""
import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle
import argparse
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from storage.embedding_storage import EmbeddingStorageManager
from storage.database_manager import DatabaseManager


# Paths
GROUND_TRUTH_PATH = Path(__file__).parent.parent / "groundtruth" / "ground_truth_actual_pages.json"
MODELS_DIR = Path(__file__).parent.parent.parent / "models"
RESULTS_DIR = Path(__file__).parent.parent.parent / "results"

# Available models (matching create_embeddings.py)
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


def load_ground_truth(from_database=True, verified_only=True, min_verification_count=1):
    """
    Load ground truth labels from PostgreSQL or JSON file

    Args:
        from_database: If True, load from PostgreSQL kbd_f_pages table
        verified_only: If True, only include verified documents (requires from_database=True)
        min_verification_count: Minimum verification_count required (default: 1)

    Returns:
        dict: {filename: label, ...} where label is "First" or "Following"
    """
    print("\n📋 Loading ground truth labels...")

    if from_database:
        # Load directly from PostgreSQL
        print(f"   Source: PostgreSQL kbd_f_pages table")
        if verified_only:
            print(f"   Filter: verification_count >= {min_verification_count}")

        # Use DatabaseManager to query
        db = DatabaseManager()
        db.connect()

        try:
            # Query to get filename and page_type
            if verified_only:
                query = """
                    SELECT p.filename, p.page_type
                    FROM kbd_f_pages p
                    INNER JOIN kbd_f_documents d ON p.document_id = d.id
                    WHERE p.filename IS NOT NULL
                      AND p.page_type IS NOT NULL
                      AND d.verification_count >= %s
                    ORDER BY p.filename;
                """
                rows = db.execute_query(query, (min_verification_count,))
            else:
                query = """
                    SELECT filename, page_type
                    FROM kbd_f_pages
                    WHERE filename IS NOT NULL
                      AND page_type IS NOT NULL
                    ORDER BY filename;
                """
                rows = db.execute_query(query)

            # Map page_type codes to labels
            page_type_map = {
                'N': 'First',      # N = New/First page
                'F': 'Following'   # F = Following page
            }

            ground_truth = {}
            for row in rows:
                filename = row['filename']
                page_type_code = row['page_type']

                # Map to label
                label = page_type_map.get(page_type_code, page_type_code)
                ground_truth[filename] = label

            db.disconnect()

        except Exception as e:
            db.disconnect()
            raise Exception(f"Failed to load ground truth from database: {e}")

    else:
        # Load from JSON file (fallback)
        print(f"   Source: JSON file ({GROUND_TRUTH_PATH})")

        if not GROUND_TRUTH_PATH.exists():
            raise FileNotFoundError(f"Ground truth file not found: {GROUND_TRUTH_PATH}")

        with open(GROUND_TRUTH_PATH, 'r') as f:
            ground_truth = json.load(f)

    print(f"   ✅ Loaded {len(ground_truth)} labels")

    # Count labels
    first_count = sum(1 for v in ground_truth.values() if v == "First")
    following_count = sum(1 for v in ground_truth.values() if v == "Following")

    print(f"   📊 First pages: {first_count}")
    print(f"   📊 Following pages: {following_count}")

    return ground_truth


def get_embeddings_from_milvus(
    storage_manager: EmbeddingStorageManager,
    model_name: str,
    text_percentage: float = 1.0
):
    """
    Retrieve all embeddings directly from Milvus using page_unique_id and text_percentage
    """
    print(f"\n🔍 Retrieving embeddings from Milvus...")
    print(f"   Model: {model_name}")
    print(f"   Text percentage: {text_percentage*100:.0f}%")

    # Get model dimension
    model_query = "SELECT embedding_dimension FROM embedding_models WHERE model_name = %s"
    model_result = storage_manager.db.execute_query(model_query, (model_name,))
    if not model_result:
        print(f"   ⚠️  Model '{model_name}' not found in database - skipping")
        return {}

    embedding_dimension = model_result[0]['embedding_dimension']
    collection_name = f"embeddings_{embedding_dimension}"

    # Get collection
    collection = storage_manager.milvus.get_collection(collection_name)
    if not collection:
        print(f"   ⚠️  Collection '{collection_name}' not found - skipping")
        return {}

    # Load collection to memory for querying
    collection.load()

    # Query all vectors with the specific text_percentage
    filter_expr = f"text_percentage == {text_percentage}"
    print(f"   🔎 Querying collection with filter: {filter_expr}")

    # Query to get all vectors
    results = collection.query(
        expr=filter_expr,
        output_fields=["page_unique_id", "embedding"],
        limit=10000
    )

    print(f"   ✅ Found {len(results)} vectors")

    # Build embeddings dict {filename: vector}
    # Need to map page_unique_id to filename using kbd_f_pages table
    embeddings = {}

    # Get all page_unique_id to filename mappings
    mapping_query = """
    SELECT page_unique_id, filename
    FROM kbd_f_pages
    WHERE page_unique_id IS NOT NULL
    """
    mappings = storage_manager.db.execute_query(mapping_query)
    page_unique_id_to_filename = {m['page_unique_id']: m['filename'] for m in mappings}

    for result in results:
        page_unique_id = result.get('page_unique_id')
        embedding = result.get('embedding')

        if page_unique_id and embedding:
            # Map page_unique_id to filename
            filename = page_unique_id_to_filename.get(page_unique_id)
            if filename:
                embeddings[filename] = np.array(embedding)

    print(f"   ✅ Retrieved {len(embeddings)} embeddings")
    print(f"   📝 Mapped to {len(embeddings)} filenames")
    return embeddings


def prepare_training_data(embeddings: dict, ground_truth: dict):
    """Prepare training data by matching embeddings with ground truth"""
    print("\n🔧 Preparing training data...")

    X = []
    y = []
    filenames = []

    matched = 0
    unmatched = 0

    for filename, label in ground_truth.items():
        if filename in embeddings:
            X.append(embeddings[filename])
            y.append(1 if label == "First" else 0)
            filenames.append(filename)
            matched += 1
        else:
            unmatched += 1

    X = np.array(X)
    y = np.array(y)

    print(f"   ✅ Matched {matched} samples")
    if unmatched > 0:
        print(f"   ⚠️  Unmatched {unmatched} samples (no embedding found)")

    if len(X) > 0:
        print(f"   📊 Feature matrix shape: {X.shape}")
        print(f"   📊 First pages: {sum(y)} ({sum(y)/len(y)*100:.1f}%)")
        print(f"   📊 Following pages: {len(y) - sum(y)} ({(len(y)-sum(y))/len(y)*100:.1f}%)")

    return X, y, filenames


def train_and_evaluate(X, y, filenames, k_neighbors=3):
    """Train KNN classifier and evaluate"""
    print(f"\n🤖 Training KNN classifier (k={k_neighbors})...")

    # Split data
    X_train, X_test, y_train, y_test, train_files, test_files = train_test_split(
        X, y, filenames, test_size=0.2, random_state=42, stratify=y
    )

    print(f"   📊 Train set: {len(X_train)} samples")
    print(f"   📊 Test set: {len(X_test)} samples")

    # Train model
    model = KNeighborsClassifier(n_neighbors=k_neighbors)
    model.fit(X_train, y_train)
    model._fit_X_filenames = train_files

    print(f"   ✅ Model trained!")

    # Cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    print(f"\n📊 Cross-validation (5-fold):")
    print(f"   Mean accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    # Test set evaluation
    y_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)

    print(f"\n📊 Test Set Results:")
    print(f"   Accuracy: {test_accuracy:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n   Confusion Matrix:")
    print(f"                Predicted")
    print(f"                Following  First")
    print(f"   Actual")
    print(f"   Following    {cm[0][0]:8d}  {cm[0][1]:5d}")
    print(f"   First        {cm[1][0]:8d}  {cm[1][1]:5d}")

    # Classification report
    clf_report = classification_report(
        y_test, y_pred,
        target_names=['Following', 'First'],
        digits=4,
        output_dict=True
    )

    # Results dataframes for BOTH train and test
    # Train predictions
    y_train_pred = model.predict(X_train)
    train_df = pd.DataFrame({
        'filename': train_files,
        'actual': ['First' if label == 1 else 'Following' for label in y_train],
        'predicted': ['First' if pred == 1 else 'Following' for pred in y_train_pred],
        'correct': y_train == y_train_pred,
        'split_type': 'train'
    })

    # Test predictions
    test_df = pd.DataFrame({
        'filename': test_files,
        'actual': ['First' if label == 1 else 'Following' for label in y_test],
        'predicted': ['First' if pred == 1 else 'Following' for pred in y_pred],
        'correct': y_test == y_pred,
        'split_type': 'test'
    })

    # Combine train and test
    results_df = pd.concat([train_df, test_df], ignore_index=True)

    return model, results_df, {
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'test_accuracy': test_accuracy,
        'n_train': len(X_train),
        'n_test': len(X_test),
        'confusion_matrix': cm.tolist(),
        'classification_report': clf_report
    }


def store_experiment_in_database(db: DatabaseManager, experiment_data: dict, predictions_df: pd.DataFrame):
    """Store experiment results in database"""
    print(f"\n💾 Storing experiment results in database...")

    # Get page_id and page_unique_id for each filename
    filename_to_page = {}
    if len(predictions_df) > 0:
        # Get mappings from database
        filenames = "','".join(predictions_df['filename'].unique())
        mapping_query = f"""
        SELECT filename, id as page_id, page_unique_id
        FROM kbd_f_pages
        WHERE filename IN ('{filenames}')
        """
        mappings = db.execute_query(mapping_query)
        filename_to_page = {m['filename']: {'page_id': m['page_id'], 'page_unique_id': m['page_unique_id']} for m in mappings}

    # Insert experiment record
    insert_exp = """
    INSERT INTO ff_experiments (
        experiment_name, model_key, model_name, embedding_dimension,
        text_percentage, k_neighbors, n_samples, n_train_samples, n_test_samples,
        cv_mean_accuracy, cv_std_accuracy, test_accuracy,
        confusion_matrix, classification_report, notes
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    RETURNING id
    """

    experiment_id = db.execute_insert(
        insert_exp,
        (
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
            json.dumps(experiment_data['confusion_matrix']),
            json.dumps(experiment_data['classification_report']),
            experiment_data.get('notes')
        )
    )

    print(f"   ✅ Experiment record created (ID: {experiment_id})")

    # Insert predictions (both train and test)
    print(f"   💾 Storing {len(predictions_df)} predictions (train + test)...")

    for _, row in predictions_df.iterrows():
        # Get page info
        page_info = filename_to_page.get(row['filename'], {})
        page_id = page_info.get('page_id')
        page_unique_id = page_info.get('page_unique_id')

        insert_pred = """
        INSERT INTO ff_predictions (
            experiment_id, filename, page_id, page_unique_id,
            actual_label, predicted_label, is_correct, split_type
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """
        db.execute_update(
            insert_pred,
            (experiment_id, row['filename'], page_id, page_unique_id,
             row['actual'], row['predicted'], row['correct'], row['split_type'])
        )

    print(f"   ✅ All predictions stored (train + test)")

    return experiment_id


def run_experiment_for_model(
    model_key: str,
    storage_manager: EmbeddingStorageManager,
    ground_truth: dict,
    k_neighbors: int = 3,
    text_percentage: float = 1.0
):
    """Run experiment for a single model"""
    model_info = AVAILABLE_MODELS[model_key]
    model_name = model_info['name']

    print("\n" + "=" * 70)
    print(f"EXPERIMENT: {model_key.upper()}")
    print(f"Model: {model_name}")
    print(f"Dimension: {model_info['dimension']}")
    print("=" * 70)

    try:
        # Get embeddings
        embeddings = get_embeddings_from_milvus(storage_manager, model_name, text_percentage)

        if len(embeddings) == 0:
            print(f"\n⚠️  No embeddings found for {model_key} - skipping")
            return None

        # Prepare data
        X, y, filenames = prepare_training_data(embeddings, ground_truth)

        if len(X) == 0:
            print(f"\n⚠️  No training data available for {model_key} - skipping")
            return None

        # Train and evaluate
        model, results_df, metrics = train_and_evaluate(X, y, filenames, k_neighbors)

        # Save model and CSV results
        model_output = MODELS_DIR / f"ff_knn_model_{model_key}.pkl"
        results_output = RESULTS_DIR / f"ff_experiment_{model_key}.csv"

        model_output.parent.mkdir(parents=True, exist_ok=True)
        results_output.parent.mkdir(parents=True, exist_ok=True)

        with open(model_output, 'wb') as f:
            pickle.dump(model, f)

        results_df.to_csv(results_output, index=False)

        # Store in database
        experiment_data = {
            'experiment_name': f"FF_Classification_{model_key}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'model_key': model_key,
            'model_name': model_name,
            'dimension': model_info['dimension'],
            'text_percentage': text_percentage,
            'k_neighbors': k_neighbors,
            'n_samples': len(X),
            'n_train': metrics['n_train'],
            'n_test': metrics['n_test'],
            'cv_mean': metrics['cv_mean'],
            'cv_std': metrics['cv_std'],
            'test_accuracy': metrics['test_accuracy'],
            'confusion_matrix': metrics['confusion_matrix'],
            'classification_report': metrics['classification_report'],
            'notes': f"Multi-model experiment using {model_info['description']}"
        }

        experiment_id = store_experiment_in_database(storage_manager.db, experiment_data, results_df)

        print(f"\n💾 Saved:")
        print(f"   Database (Experiment ID: {experiment_id})")
        print(f"   Model: {model_output}")
        print(f"   Results CSV: {results_output}")

        # Error analysis
        errors = results_df[~results_df['correct']]
        if len(errors) > 0:
            print(f"\n❌ Misclassified samples ({len(errors)}):")
            for _, row in errors.head(5).iterrows():
                print(f"   {row['filename']}: {row['actual']} → {row['predicted']}")
            if len(errors) > 5:
                print(f"   ... and {len(errors) - 5} more")

        return {
            **experiment_data,
            'experiment_id': experiment_id
        }

    except Exception as e:
        print(f"\n❌ Error with model {model_key}: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    """Main experiment workflow"""
    parser = argparse.ArgumentParser(
        description='First/Following classification experiment',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default model (gemma), load ground truth from database
  python run_first_following_experiment.py

  # Run specific model
  python run_first_following_experiment.py --model minilm

  # Run all models
  python run_first_following_experiment.py --all

  # Load from JSON file instead of database
  python run_first_following_experiment.py --from-json

  # Include all documents (not just verified)
  python run_first_following_experiment.py --all-documents
        """
    )
    parser.add_argument('--model', type=str, help='Model to use (gemma, minilm, mpnet)')
    parser.add_argument('--all', action='store_true', help='Run experiments for all models')
    parser.add_argument('--k', type=int, default=3, help='K neighbors for KNN (default: 3)')
    parser.add_argument('--from-json', action='store_true',
                        help='Load ground truth from JSON file instead of database')
    parser.add_argument('--all-documents', action='store_true',
                        help='Include all documents (not just verified ones)')
    parser.add_argument('--min-verification', type=int, default=1,
                        help='Minimum verification count (default: 1)')
    args = parser.parse_args()

    print("=" * 70)
    print("FIRST/FOLLOWING PAGE CLASSIFICATION EXPERIMENT")
    print("Multi-Model Support with Database Storage")
    print("=" * 70)

    try:
        # Load ground truth
        ground_truth = load_ground_truth(
            from_database=not args.from_json,
            verified_only=not args.all_documents,
            min_verification_count=args.min_verification
        )

        # Determine models
        if args.all:
            selected_models = list(AVAILABLE_MODELS.keys())
        elif args.model:
            if args.model not in AVAILABLE_MODELS:
                print(f"\n❌ Unknown model: {args.model}")
                print(f"Available: {', '.join(AVAILABLE_MODELS.keys())}")
                return
            selected_models = [args.model]
        else:
            selected_models = ['gemma']

        print(f"\n🤖 Selected models: {', '.join([m.upper() for m in selected_models])}")

        # Connect to databases
        print("\n🔌 Connecting to databases...")
        storage_manager = EmbeddingStorageManager()
        storage_manager.connect()

        # Run experiments
        all_results = []

        for model_key in selected_models:
            result = run_experiment_for_model(
                model_key,
                storage_manager,
                ground_truth,
                k_neighbors=args.k
            )
            if result:
                all_results.append(result)

        # Compare results
        if len(all_results) > 1:
            print("\n" + "=" * 70)
            print("MODEL COMPARISON")
            print("=" * 70)

            print(f"\n{'Model':<15} {'Dimension':<12} {'Samples':<10} {'CV Accuracy':<18} {'Test Accuracy':<15}")
            print("-" * 75)
            for res in sorted(all_results, key=lambda x: x['test_accuracy'], reverse=True):
                print(f"{res['model_key']:<15} {res['dimension']:<12} {res['n_samples']:<10} "
                      f"{res['cv_mean']:.4f} ± {res['cv_std']*2:.4f}    {res['test_accuracy']:.4f}")

            best = max(all_results, key=lambda x: x['test_accuracy'])
            print(f"\n🏆 Best model: {best['model_key'].upper()} (Test accuracy: {best['test_accuracy']:.4f})")

        elif len(all_results) == 1:
            res = all_results[0]
            print("\n" + "=" * 70)
            print("✅ EXPERIMENT COMPLETED!")
            print("=" * 70)
            print(f"\n📊 Results for {res['model_key'].upper()}:")
            print(f"   CV accuracy: {res['cv_mean']:.4f} (+/- {res['cv_std']*2:.4f})")
            print(f"   Test accuracy: {res['test_accuracy']:.4f}")
            print(f"   Database ID: {res['experiment_id']}")

        storage_manager.disconnect()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
