"""
First/Following Page Inference - Classify New Documents
Uses existing reader infrastructure and trained models
"""
import sys
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import argparse
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from storage.embedding_storage import EmbeddingStorageManager
from readers.reader_factory import ReaderFactory
from utils.text_processor import TextProcessor
from utils.config import Config


# Paths
MODELS_DIR = Path(__file__).parent.parent.parent / "models"
DATA_TEST_DIR = Path(__file__).parent.parent.parent / "data" / "test"
RESULTS_DIR = Path(__file__).parent.parent.parent / "results"

# Available models (must match training)
AVAILABLE_MODELS = {
    'gemma': 'google/embeddinggemma-300m',
    'minilm': 'sentence-transformers/all-MiniLM-L6-v2',
    'mpnet': 'sentence-transformers/all-mpnet-base-v2'
}


def load_trained_model(model_key: str):
    """Load trained KNN model"""
    model_path = MODELS_DIR / f"ff_knn_model_{model_key}.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n"
            f"Run experiment first: python run_first_following_experiment.py --model {model_key}"
        )

    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    print(f"✅ Loaded model: {model_path}")
    print(f"   K neighbors: {model.n_neighbors}")

    return model


def generate_embedding_for_text(
    storage_manager: EmbeddingStorageManager,
    text: str,
    model_name: str
) -> np.ndarray:
    """Generate embedding for text using existing embedder infrastructure"""
    # Get embedder (uses same infrastructure as training)
    embedder = storage_manager.get_embedder(model_name)

    # Truncate text (same as training)
    processed_text = TextProcessor.truncate_text(text, max_chars=Config.MAX_TEXT_LENGTH)

    # Generate embedding
    embedding = embedder.embed_text(processed_text, task_type="retrieval_document")

    return embedding


def classify_documents(
    input_path: Path,
    model_key: str = 'gemma',
    save_results: bool = True
):
    """
    Classify documents as First/Following pages

    Args:
        input_path: Path to file or directory
        model_key: Model to use (gemma, minilm, mpnet)
        save_results: Whether to save results to CSV
    """
    print("=" * 70)
    print("FIRST/FOLLOWING PAGE CLASSIFICATION - INFERENCE")
    print("=" * 70)

    if model_key not in AVAILABLE_MODELS:
        raise ValueError(f"Unknown model: {model_key}. Available: {', '.join(AVAILABLE_MODELS.keys())}")

    model_name = AVAILABLE_MODELS[model_key]

    print(f"\n🤖 Model: {model_key.upper()}")
    print(f"   {model_name}")

    # Load trained model
    print(f"\n📦 Loading trained model...")
    model = load_trained_model(model_key)

    # Get files to process using ReaderFactory
    reader = ReaderFactory()
    supported_extensions = reader.get_supported_extensions()

    if input_path.is_file():
        files = [input_path]
    elif input_path.is_dir():
        files = []
        for ext in supported_extensions:
            files.extend(list(input_path.glob(f"*{ext}")))
    else:
        raise ValueError(f"Invalid path: {input_path}")

    if len(files) == 0:
        print(f"\n⚠️  No files found in {input_path}")
        print(f"   Supported formats: {', '.join(supported_extensions)}")
        return

    print(f"\n📄 Found {len(files)} file(s) to classify")

    # Initialize storage manager
    print(f"\n🔧 Initializing...")
    storage_manager = EmbeddingStorageManager()
    storage_manager.connect()

    # Process each file
    results = []

    print(f"\n🔍 Processing files...")
    for file_path in files:
        try:
            # Read file using ReaderFactory
            text = reader.read_file(file_path)

            if not text or len(text.strip()) == 0:
                print(f"   ⚠️  {file_path.name}: Empty file, skipping")
                continue

            # Generate embedding (same process as training)
            embedding = generate_embedding_for_text(storage_manager, text, model_name)

            if embedding is None:
                print(f"   ⚠️  {file_path.name}: Failed to generate embedding")
                continue

            # Predict using trained model
            prediction = model.predict([embedding])[0]
            label = "First" if prediction == 1 else "Following"

            # Get confidence if available
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba([embedding])[0]
                confidence = max(proba)
            else:
                confidence = None

            results.append({
                'filename': file_path.name,
                'filepath': str(file_path),
                'prediction': label,
                'confidence': confidence,
                'text_length': len(text)
            })

            conf_str = f" (confidence: {confidence:.2%})" if confidence else ""
            print(f"   ✅ {file_path.name}: {label}{conf_str}")

        except Exception as e:
            print(f"   ❌ {file_path.name}: Error - {e}")
            results.append({
                'filename': file_path.name,
                'filepath': str(file_path),
                'prediction': 'ERROR',
                'confidence': None,
                'text_length': 0,
                'error': str(e)
            })

    storage_manager.disconnect()

    # Create results dataframe
    results_df = pd.DataFrame(results)

    # Print summary
    print("\n" + "=" * 70)
    print("CLASSIFICATION RESULTS")
    print("=" * 70)

    if len(results_df) > 0:
        first_count = len(results_df[results_df['prediction'] == 'First'])
        following_count = len(results_df[results_df['prediction'] == 'Following'])
        error_count = len(results_df[results_df['prediction'] == 'ERROR'])

        print(f"\n📊 Summary:")
        print(f"   Total files: {len(results_df)}")
        print(f"   First pages: {first_count}")
        print(f"   Following pages: {following_count}")
        if error_count > 0:
            print(f"   Errors: {error_count}")

        # Display results table
        print(f"\n📋 Detailed Results:")
        display_df = results_df[['filename', 'prediction', 'confidence']].copy()
        if 'confidence' in display_df.columns:
            display_df['confidence'] = display_df['confidence'].apply(
                lambda x: f"{x:.2%}" if x is not None else "N/A"
            )
        print(display_df.to_string(index=False))

        # Save results
        if save_results:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = RESULTS_DIR / f"inference_{model_key}_{timestamp}.csv"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            results_df.to_csv(output_path, index=False)
            print(f"\n💾 Results saved to: {output_path}")

    return results_df


def main():
    """Main inference workflow"""
    parser = argparse.ArgumentParser(
        description='Classify invoice pages as First/Following',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Classify all files in default test directory
  python run_inference.py

  # Classify files in specific directory
  python run_inference.py --input path/to/documents

  # Classify single file
  python run_inference.py --file invoice_page.txt

  # Use different model
  python run_inference.py --model minilm
        """
    )
    parser.add_argument('--input', type=str, help='Input directory path')
    parser.add_argument('--file', type=str, help='Single file to classify')
    parser.add_argument('--model', type=str, default='gemma',
                        help='Model to use (gemma, minilm, mpnet)')
    parser.add_argument('--no-save', action='store_true',
                        help='Do not save results to CSV')
    args = parser.parse_args()

    try:
        # Determine input path
        if args.file:
            input_path = Path(args.file)
        elif args.input:
            input_path = Path(args.input)
        else:
            # Default to data/test directory
            input_path = DATA_TEST_DIR
            print(f"Using default test directory: {input_path}")

        if not input_path.exists():
            print(f"❌ Path does not exist: {input_path}")
            if input_path == DATA_TEST_DIR:
                print(f"\n💡 Place your invoice pages in: {DATA_TEST_DIR}")
                print(f"   Supported formats: .txt, .pdf, .md, .json")
            return

        # Run classification
        classify_documents(
            input_path,
            model_key=args.model,
            save_results=not args.no_save
        )

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
