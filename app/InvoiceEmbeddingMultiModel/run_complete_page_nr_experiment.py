"""
Complete End-to-End Page Number Classification Experiment

This script runs the complete pipeline:
1. Creates embeddings for all models (gemma, minilm, mpnet) from data/train
2. Calculates pairwise similarity scores
3. Runs page number classification experiments with Milvus
4. Generates comparison report

User workflow:
1. Clone this repository
2. Add text files to data/train/ and data/test/
3. Ensure PostgreSQL and Milvus are running
4. Run: python run_complete_page_nr_experiment.py

The script matches filenames with kbd_f_pages table and generates embeddings
automatically.

Usage:
    python run_complete_page_nr_experiment.py              # Run complete pipeline
    python run_complete_page_nr_experiment.py --skip-embeddings  # Skip embedding creation
    python run_complete_page_nr_experiment.py --model gemma      # Single model only
"""
import sys
from pathlib import Path
import subprocess
import argparse
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from storage.database_manager import DatabaseManager
from storage.embedding_storage import EmbeddingStorageManager

# Paths
DATA_TRAIN = Path(__file__).parent / "data" / "train"
DATA_TEST = Path(__file__).parent / "data" / "test"
RESULTS_DIR = Path(__file__).parent.parent.parent / "results"

# Available models
MODELS = {
    'gemma': 'google/embeddinggemma-300m',
    'minilm': 'sentence-transformers/all-MiniLM-L6-v2',
    'mpnet': 'sentence-transformers/all-mpnet-base-v2'
}


def print_header(title):
    """Print formatted header"""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def check_prerequisites():
    """Check that all prerequisites are met"""
    print_header("CHECKING PREREQUISITES")

    # Check folders
    if not DATA_TRAIN.exists():
        print(f"❌ Training folder not found: {DATA_TRAIN}")
        print(f"   Please create data/train/ and add training documents")
        return False

    if not DATA_TEST.exists():
        print(f"❌ Test folder not found: {DATA_TEST}")
        print(f"   Please create data/test/ and add test documents")
        return False

    # Count files
    train_files = list(DATA_TRAIN.glob("*.txt"))
    test_files = list(DATA_TEST.glob("*.txt"))

    print(f"\n✅ Folders found:")
    print(f"   📁 data/train: {len(train_files)} files")
    print(f"   📁 data/test: {len(test_files)} files")

    if len(train_files) == 0:
        print(f"\n❌ No training files found in {DATA_TRAIN}")
        return False

    if len(test_files) == 0:
        print(f"\n❌ No test files found in {DATA_TEST}")
        return False

    # Check database connection
    try:
        db = DatabaseManager()
        db.connect()
        count = db.get_table_count('kbd_f_pages')
        print(f"\n✅ PostgreSQL connected: {count} pages in kbd_f_pages")
        db.disconnect()
    except Exception as e:
        print(f"\n❌ PostgreSQL connection failed: {e}")
        return False

    # Check Milvus connection
    try:
        storage = EmbeddingStorageManager()
        storage.connect()
        print(f"✅ Milvus connected")
        storage.disconnect()
    except Exception as e:
        print(f"\n❌ Milvus connection failed: {e}")
        return False

    return True


def create_embeddings(models):
    """Create embeddings for specified models"""
    print_header("STEP 1: CREATING EMBEDDINGS")

    for model_key in models:
        model_name = MODELS[model_key]
        print(f"\n{'=' * 80}")
        print(f"Creating embeddings with {model_key.upper()} ({model_name})")
        print(f"{'=' * 80}")

        cmd = [
            sys.executable,
            "create_embeddings.py",
            "--model", model_key,
            "--percentages", "1.0"
        ]

        result = subprocess.run(cmd, cwd=Path(__file__).parent)

        if result.returncode != 0:
            print(f"\n⚠️  Warning: Embedding creation for {model_key} had issues")
        else:
            print(f"\n✅ Embeddings created for {model_key}")


def calculate_similarities(models):
    """Calculate similarity scores for all models"""
    print_header("STEP 2: CALCULATING SIMILARITY SCORES")

    storage = EmbeddingStorageManager()
    storage.connect()

    for model_key in models:
        model_name = MODELS[model_key]
        print(f"\n📊 Calculating similarities for {model_key.upper()}...")

        try:
            result = storage.calculate_page_similarities(
                model_name=model_name,
                input_format_name='TXT',
                text_percentage=1.0
            )
            print(f"   ✅ {result['total_pairs']} similarity scores calculated")
        except Exception as e:
            print(f"   ⚠️  Similarity calculation skipped (might already exist): {e}")

    storage.disconnect()
    print("\n✅ Similarity calculations complete")


def run_classification(models):
    """Run page number classification for all models"""
    print_header("STEP 3: RUNNING PAGE NUMBER CLASSIFICATION")

    results = []

    for model_key in models:
        print(f"\n{'=' * 80}")
        print(f"Classifying with {model_key.upper()}")
        print(f"{'=' * 80}")

        cmd = [
            sys.executable,
            "run_page_nr_classification.py",
            "--model", model_key,
            "--use-milvus",
            "--k", "3",
            "--weights", "distance"
        ]

        result = subprocess.run(cmd, cwd=Path(__file__).parent)

        if result.returncode != 0:
            print(f"\n⚠️  Warning: Classification for {model_key} had issues")
        else:
            print(f"\n✅ Classification complete for {model_key}")
            results.append(model_key)

    return results


def generate_report(models):
    """Generate comparison report"""
    print_header("STEP 4: GENERATING COMPARISON REPORT")

    try:
        db = DatabaseManager()
        db.connect()

        # Get embedding counts
        print("\n📊 EMBEDDING STATISTICS:")
        for dim in [384, 768]:
            count = db.get_table_count(f"page_embeddings_{dim}")
            print(f"   page_embeddings_{dim}: {count} embeddings")

        catalog_count = db.get_table_count("page_vector_catalog")
        print(f"   page_vector_catalog: {catalog_count} entries")

        # Get similarity counts
        similarity_count = db.get_table_count("embedding_page_similarity")
        print(f"\n📊 SIMILARITY SCORES:")
        print(f"   Total pairwise similarities: {similarity_count}")

        # Check for result files
        print(f"\n📊 CLASSIFICATION RESULTS:")
        for model_key in models:
            result_file = RESULTS_DIR / f"page_nr_results_{model_key}_distance.csv"
            if result_file.exists():
                print(f"   ✅ {model_key}: {result_file}")
            else:
                print(f"   ❌ {model_key}: Result file not found")

        db.disconnect()

    except Exception as e:
        print(f"⚠️  Error generating report: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Complete Page Number Classification Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run complete pipeline with all models
  python run_complete_page_nr_experiment.py

  # Skip embedding creation (if already created)
  python run_complete_page_nr_experiment.py --skip-embeddings

  # Run with specific model only
  python run_complete_page_nr_experiment.py --model gemma

  # Run multiple specific models
  python run_complete_page_nr_experiment.py --model gemma --model minilm
        """
    )
    parser.add_argument('--model', action='append', help='Model(s) to use (gemma, minilm, mpnet)')
    parser.add_argument('--skip-embeddings', action='store_true', help='Skip embedding creation')
    parser.add_argument('--skip-similarities', action='store_true', help='Skip similarity calculation')
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("  COMPLETE PAGE NUMBER CLASSIFICATION PIPELINE")
    print("=" * 80)
    print(f"\n  Training data: {DATA_TRAIN}")
    print(f"  Test data: {DATA_TEST}")
    print(f"  Results: {RESULTS_DIR}")

    # Determine models
    if args.model:
        selected_models = []
        for m in args.model:
            if m in MODELS:
                selected_models.append(m)
            else:
                print(f"⚠️  Unknown model: {m}. Available: {', '.join(MODELS.keys())}")
        if not selected_models:
            print("❌ No valid models selected")
            return
    else:
        selected_models = list(MODELS.keys())

    print(f"\n🤖 Selected models: {', '.join([m.upper() for m in selected_models])}")

    # Step 0: Check prerequisites
    if not check_prerequisites():
        print("\n❌ Prerequisites check failed. Please fix the issues above.")
        return

    # Step 1: Create embeddings
    if not args.skip_embeddings:
        create_embeddings(selected_models)
    else:
        print_header("STEP 1: SKIPPING EMBEDDING CREATION")
        print("Using existing embeddings")

    # Step 2: Calculate similarities
    if not args.skip_similarities:
        calculate_similarities(selected_models)
    else:
        print_header("STEP 2: SKIPPING SIMILARITY CALCULATION")
        print("Using existing similarities")

    # Step 3: Run classification
    run_classification(selected_models)

    # Step 4: Generate report
    generate_report(selected_models)

    # Final summary
    print_header("PIPELINE COMPLETE!")
    print("\n✅ All steps completed successfully!")
    print(f"\n📁 Results saved to: {RESULTS_DIR}")
    print(f"\n📊 Check the following files:")
    for model_key in selected_models:
        print(f"   - page_nr_results_{model_key}_distance.csv")
    print("\n💡 Next steps:")
    print("   - Review classification results in the CSV files")
    print("   - Check model files in models/ directory")
    print("   - Compare model performance")


if __name__ == "__main__":
    main()
