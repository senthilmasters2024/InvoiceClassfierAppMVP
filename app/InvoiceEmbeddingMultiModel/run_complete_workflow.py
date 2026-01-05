"""
Complete End-to-End Workflow for First/Following Classification

User places files:
- Training documents: data/train/ (with ground truth in database)
- Test documents: data/test/

This script automatically:
1. Loads ground truth from database
2. Creates embeddings for training documents
3. Trains KNN classifiers (multiple models)
4. Creates embeddings for test documents
5. Runs predictions on test documents
6. Generates comparative analysis

Usage:
    python run_complete_workflow.py                    # Use all models
    python run_complete_workflow.py --model gemma      # Single model
    python run_complete_workflow.py --quick            # Skip training, just predict
"""
import sys
from pathlib import Path
import argparse
import pandas as pd
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from storage.embedding_storage import EmbeddingStorageManager
from storage.database_manager import DatabaseManager
from readers.reader_factory import ReaderFactory
from utils.text_processor import TextProcessor
from utils.config import Config

# Paths
TRAIN_FOLDER = Path(__file__).parent / "data" / "train"  # InvoiceEmbeddingMultiModel/data/train
TEST_FOLDER = Path(__file__).parent / "data" / "test"  # InvoiceEmbeddingMultiModel/data/test
MODELS_DIR = Path(__file__).parent.parent.parent / "models"
RESULTS_DIR = Path(__file__).parent / "results"  # InvoiceEmbeddingMultiModel/results

# Available models
AVAILABLE_MODELS = {
    'gemma': {
        'name': 'google/embeddinggemma-300m',
        'dimension': 768,
        'description': 'Google EmbeddingGemma - High quality'
    },
    'minilm': {
        'name': 'sentence-transformers/all-MiniLM-L6-v2',
        'dimension': 384,
        'description': 'Sentence Transformer MiniLM - Fast'
    },
    'mpnet': {
        'name': 'sentence-transformers/all-mpnet-base-v2',
        'dimension': 768,
        'description': 'Sentence Transformer MPNet - Balanced'
    }
}


def print_section(title):
    """Print section header"""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def check_folders():
    """Check that required folders exist"""
    print_section("CHECKING FOLDERS")

    if not TRAIN_FOLDER.exists():
        print(f"❌ Training folder not found: {TRAIN_FOLDER}")
        print(f"   Please create it and add training documents")
        return False

    if not TEST_FOLDER.exists():
        print(f"⚠️  Test folder not found: {TEST_FOLDER}")
        print(f"   Creating it...")
        TEST_FOLDER.mkdir(parents=True, exist_ok=True)

    # Count files
    reader = ReaderFactory()
    supported_ext = reader.get_supported_extensions()

    train_files = []
    for ext in supported_ext:
        train_files.extend(list(TRAIN_FOLDER.glob(f"*{ext}")))

    test_files = []
    for ext in supported_ext:
        test_files.extend(list(TEST_FOLDER.glob(f"*{ext}")))

    print(f"\n✅ Folders ready:")
    print(f"   📁 Training: {TRAIN_FOLDER}")
    print(f"      Files: {len(train_files)} documents")
    print(f"   📁 Test: {TEST_FOLDER}")
    print(f"      Files: {len(test_files)} documents")

    if len(train_files) == 0:
        print(f"\n❌ No training documents found!")
        return False

    if len(test_files) == 0:
        print(f"\n⚠️  No test documents found in {TEST_FOLDER}")
        print(f"   Please add documents to classify")
        return False

    return True


def load_ground_truth():
    """Load ground truth from database"""
    print_section("LOADING GROUND TRUTH")

    db = DatabaseManager()
    db.connect()

    try:
        query = """
            SELECT p.filename, p.page_type
            FROM kbd_f_pages p
            INNER JOIN kbd_f_documents d ON p.document_id = d.id
            WHERE p.filename IS NOT NULL
              AND p.page_type IS NOT NULL
              AND d.verification_count >= 1
            ORDER BY p.filename;
        """
        rows = db.execute_query(query)

        page_type_map = {'N': 'First', 'F': 'Following'}

        ground_truth = {}
        for row in rows:
            filename = row['filename']
            page_type_code = row['page_type']
            label = page_type_map.get(page_type_code, page_type_code)
            ground_truth[filename] = label

        db.disconnect()

        first_count = sum(1 for v in ground_truth.values() if v == "First")
        following_count = sum(1 for v in ground_truth.values() if v == "Following")

        print(f"\n✅ Loaded {len(ground_truth)} ground truth labels from database")
        print(f"   📊 First pages: {first_count}")
        print(f"   📊 Following pages: {following_count}")

        return ground_truth

    except Exception as e:
        db.disconnect()
        raise Exception(f"Failed to load ground truth: {e}")


def create_training_embeddings(selected_models, text_percentage=1.0):
    """Create embeddings for training documents"""
    print_section("CREATING TRAINING EMBEDDINGS")

    reader = ReaderFactory()
    supported_ext = reader.get_supported_extensions()

    train_files = []
    for ext in supported_ext:
        train_files.extend(list(TRAIN_FOLDER.glob(f"*{ext}")))

    print(f"\n📄 Found {len(train_files)} training documents")
    print(f"🤖 Models: {', '.join([m.upper() for m in selected_models])}")
    print(f"📊 Text percentage: {text_percentage*100:.0f}%")

    storage_manager = EmbeddingStorageManager()
    storage_manager.connect()

    stats = {}

    for model_key in selected_models:
        model_info = AVAILABLE_MODELS[model_key]
        model_name = model_info['name']

        print(f"\n🔧 Processing with {model_key.upper()}...")

        processed = 0
        skipped = 0

        for doc_file in train_files:
            filename = doc_file.name

            try:
                # Check if embedding already exists
                base_name = doc_file.stem
                page = storage_manager.page_manager.get_page_by_unique_id_pattern(base_name)

                if not page:
                    page = storage_manager.page_manager.get_page_by_filename(filename)

                if not page:
                    skipped += 1
                    continue

                page_id = page['id']

                # Check if embedding exists
                check_query = """
                    SELECT COUNT(*) as count
                    FROM page_embeddings_768
                    WHERE page_id = %s
                      AND embedding_model_id = (
                          SELECT id FROM embedding_models WHERE model_name = %s
                      )
                      AND text_percentage = %s
                """
                result = storage_manager.db.execute_query(
                    check_query,
                    (page_id, model_name, text_percentage)
                )

                if result[0]['count'] > 0:
                    # Already exists
                    processed += 1
                    continue

                # Read and process
                text = reader.read_file(doc_file)
                if not text or len(text.strip()) == 0:
                    skipped += 1
                    continue

                # Extract percentage and truncate
                pct_text = TextProcessor.extract_percentage(text, text_percentage)
                processed_text = TextProcessor.truncate_text(pct_text, max_chars=Config.MAX_TEXT_LENGTH)

                # Store embedding
                file_ext = doc_file.suffix
                format_name = file_ext[1:].upper()

                storage_manager.store_embedding(
                    page_id=page_id,
                    text_content=processed_text,
                    model_name=model_name,
                    input_format_name=format_name,
                    format_extension=file_ext,
                    task_type='retrieval_document',
                    text_percentage=text_percentage
                )

                processed += 1

            except Exception as e:
                print(f"   ⚠️  {filename}: {str(e)}")
                skipped += 1

        stats[model_key] = {'processed': processed, 'skipped': skipped}
        print(f"   ✅ {model_key.upper()}: {processed} embeddings ready, {skipped} skipped")

    storage_manager.disconnect()

    return stats


def train_models(selected_models, ground_truth, k_neighbors=3):
    """Train KNN models"""
    print_section("TRAINING MODELS")

    import pickle
    import numpy as np
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

    storage_manager = EmbeddingStorageManager()
    storage_manager.connect()

    trained_models = {}

    for model_key in selected_models:
        model_info = AVAILABLE_MODELS[model_key]
        model_name = model_info['name']

        print(f"\n🎯 Training {model_key.upper()}...")

        # Get embeddings from Milvus
        dimension = model_info['dimension']
        collection_name = f"embeddings_{dimension}"
        collection = storage_manager.milvus.get_collection(collection_name)

        if not collection:
            print(f"   ⚠️  Collection not found, skipping")
            continue

        collection.load()

        results = collection.query(
            expr=f"text_percentage == 1.0",
            output_fields=["page_unique_id", "embedding"],
            limit=10000
        )

        # Map to filenames
        mapping_query = """
            SELECT page_unique_id, filename
            FROM kbd_f_pages
            WHERE page_unique_id IS NOT NULL
        """
        mappings = storage_manager.db.execute_query(mapping_query)
        page_unique_id_to_filename = {m['page_unique_id']: m['filename'] for m in mappings}

        # Prepare training data
        X, y, filenames = [], [], []

        for result in results:
            page_unique_id = result.get('page_unique_id')
            embedding = result.get('embedding')

            if page_unique_id and embedding:
                filename = page_unique_id_to_filename.get(page_unique_id)
                if filename and filename in ground_truth:
                    X.append(np.array(embedding))
                    y.append(1 if ground_truth[filename] == "First" else 0)
                    filenames.append(filename)

        if len(X) == 0:
            print(f"   ⚠️  No training data, skipping")
            continue

        X = np.array(X)
        y = np.array(y)

        print(f"   📊 Training samples: {len(X)}")

        # Train model
        model = KNeighborsClassifier(n_neighbors=k_neighbors)
        model.fit(X, y)
        model._fit_X_filenames = filenames

        # Save model
        model_path = MODELS_DIR / f"ff_knn_model_{model_key}.pkl"
        model_path.parent.mkdir(parents=True, exist_ok=True)

        with open(model_path, 'wb') as f:
            pickle.dump(model, f)

        print(f"   ✅ Model trained and saved: {model_path}")

        trained_models[model_key] = {
            'model': model,
            'model_name': model_name,
            'n_samples': len(X)
        }

    storage_manager.disconnect()

    return trained_models


def create_test_embeddings_and_predict(selected_models, text_percentage=1.0):
    """Create embeddings for test documents and make predictions"""
    print_section("PREDICTING TEST DOCUMENTS")

    import pickle
    import numpy as np

    reader = ReaderFactory()
    supported_ext = reader.get_supported_extensions()

    test_files = []
    for ext in supported_ext:
        test_files.extend(list(TEST_FOLDER.glob(f"*{ext}")))

    print(f"\n📄 Found {len(test_files)} test documents")

    storage_manager = EmbeddingStorageManager()
    storage_manager.connect()

    all_predictions = []

    for model_key in selected_models:
        model_info = AVAILABLE_MODELS[model_key]
        model_name = model_info['name']

        print(f"\n🔮 Predicting with {model_key.upper()}...")

        # Load trained model
        model_path = MODELS_DIR / f"ff_knn_model_{model_key}.pkl"

        if not model_path.exists():
            print(f"   ⚠️  Model not found: {model_path}")
            continue

        with open(model_path, 'rb') as f:
            model = pickle.load(f)

        # Process each test file
        for test_file in test_files:
            filename = test_file.name

            try:
                # Read file
                text = reader.read_file(test_file)
                if not text or len(text.strip()) == 0:
                    continue

                # Extract percentage and truncate
                pct_text = TextProcessor.extract_percentage(text, text_percentage)
                processed_text = TextProcessor.truncate_text(pct_text, max_chars=Config.MAX_TEXT_LENGTH)

                # Generate embedding
                embedder = storage_manager.get_embedder(model_name)
                embedding = embedder.embed_text(processed_text, task_type="retrieval_document")

                if embedding is None:
                    continue

                # Predict
                prediction = model.predict([embedding])[0]
                label = "First" if prediction == 1 else "Following"

                # Get confidence
                if hasattr(model, 'predict_proba'):
                    proba = model.predict_proba([embedding])[0]
                    confidence = max(proba)
                else:
                    # Use distance to neighbors
                    distances, indices = model.kneighbors([embedding], n_neighbors=min(3, len(model._fit_X_filenames)))
                    similarities = [1 - dist for dist in distances[0]]
                    confidence = np.mean(similarities)

                all_predictions.append({
                    'filename': filename,
                    'model': model_key,
                    'prediction': label,
                    'confidence': confidence
                })

            except Exception as e:
                print(f"   ❌ {filename}: {str(e)}")

    storage_manager.disconnect()

    return all_predictions


def generate_analysis(predictions):
    """Generate comparative analysis"""
    print_section("COMPARATIVE ANALYSIS")

    if len(predictions) == 0:
        print("\n⚠️  No predictions to analyze")
        return

    df = pd.DataFrame(predictions)

    # Pivot to compare models side-by-side
    print("\n📊 Predictions by Model:\n")

    pivot = df.pivot_table(
        index='filename',
        columns='model',
        values=['prediction', 'confidence'],
        aggfunc='first'
    )

    # Summary statistics
    print("\n📈 Summary Statistics:\n")

    summary = df.groupby('model').agg({
        'prediction': lambda x: f"{sum(x=='First')} First, {sum(x=='Following')} Following",
        'confidence': ['mean', 'min', 'max']
    })

    print(summary.to_string())

    # Model agreement
    print("\n🤝 Model Agreement:\n")

    agreement_df = df.pivot(index='filename', columns='model', values='prediction')

    if len(agreement_df.columns) > 1:
        # Check how many files have same prediction across all models
        agreement_df['all_agree'] = agreement_df.apply(
            lambda row: len(set(row.dropna())) == 1,
            axis=1
        )

        agree_count = agreement_df['all_agree'].sum()
        total_count = len(agreement_df)

        print(f"   Files where all models agree: {agree_count}/{total_count} ({agree_count/total_count*100:.1f}%)")

        # Show disagreements
        disagreements = agreement_df[~agreement_df['all_agree']]
        if len(disagreements) > 0:
            print(f"\n   ⚠️  Disagreements ({len(disagreements)} files):")
            for idx, row in disagreements.head(10).iterrows():
                preds = row.drop('all_agree').to_dict()
                print(f"      {idx}: {preds}")

    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Detailed results
    results_path = RESULTS_DIR / f"workflow_predictions_{timestamp}.csv"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_path, index=False)

    # Comparison table
    comparison_path = RESULTS_DIR / f"workflow_comparison_{timestamp}.csv"
    pivot.to_csv(comparison_path)

    print(f"\n💾 Results saved:")
    print(f"   {results_path}")
    print(f"   {comparison_path}")


def main():
    """Main workflow"""
    parser = argparse.ArgumentParser(
        description='Complete First/Following classification workflow',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run complete workflow with all models
  python run_complete_workflow.py

  # Use specific model
  python run_complete_workflow.py --model gemma

  # Skip training (use existing models)
  python run_complete_workflow.py --quick

  # Use specific models
  python run_complete_workflow.py --model gemma --model minilm
        """
    )
    parser.add_argument('--model', action='append', help='Model(s) to use (can specify multiple)')
    parser.add_argument('--all', action='store_true', help='Use all models')
    parser.add_argument('--quick', action='store_true', help='Skip training, just predict')
    parser.add_argument('--k', type=int, default=3, help='K neighbors (default: 3)')
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("  COMPLETE FIRST/FOLLOWING CLASSIFICATION WORKFLOW")
    print("=" * 80)
    print(f"\n  Training folder: {TRAIN_FOLDER}")
    print(f"  Test folder: {TEST_FOLDER}")

    try:
        # Step 1: Check folders
        if not check_folders():
            return

        # Determine models
        if args.all:
            selected_models = list(AVAILABLE_MODELS.keys())
        elif args.model:
            selected_models = []
            for m in args.model:
                if m in AVAILABLE_MODELS:
                    selected_models.append(m)
                else:
                    print(f"⚠️  Unknown model: {m}")
            if not selected_models:
                selected_models = ['gemma']
        else:
            selected_models = list(AVAILABLE_MODELS.keys())

        print(f"\n🤖 Selected models: {', '.join([m.upper() for m in selected_models])}")

        if not args.quick:
            # Step 2: Load ground truth
            ground_truth = load_ground_truth()

            # Step 3: Create training embeddings
            create_training_embeddings(selected_models)

            # Step 4: Train models
            train_models(selected_models, ground_truth, k_neighbors=args.k)
        else:
            print("\n⚡ Quick mode: Skipping training")

        # Step 5: Predict test documents
        predictions = create_test_embeddings_and_predict(selected_models)

        # Step 6: Generate analysis
        generate_analysis(predictions)

        print_section("✅ WORKFLOW COMPLETED!")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
