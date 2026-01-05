"""
Multi-Model Training Script: Create Embeddings from Training Documents

This script automatically:
1. Reads txt files from data/train folder
2. Matches files with kbd_f_pages table
3. Creates embeddings using selected model(s) and text percentages
4. Stores in PostgreSQL tables (input_formats, embedding_models, page_embeddings_*, page_vector_catalog)
5. Stores vectors in Milvus
6. Calculates and stores cosine similarities (if multiple percentages)

Usage:
    python create_embeddings.py                                    # Interactive - select models
    python create_embeddings.py --all                              # Use all local models
    python create_embeddings.py --model gemma                      # Use specific model
    python create_embeddings.py --model gemma --percentages 1.0,0.4  # Multiple text percentages
    python create_embeddings.py --all --percentages 1.0,0.4        # All models, multiple percentages
    python create_embeddings.py --list                             # List available models
"""
import sys
from pathlib import Path
from tqdm import tqdm
import argparse

sys.path.insert(0, str(Path(__file__).parent))

from storage.embedding_storage import EmbeddingStorageManager
from readers.reader_factory import ReaderFactory
from utils.config import Config
from utils.text_processor import TextProcessor


# Available embedding models
AVAILABLE_MODELS = {
    'gemma': {
        'name': 'google/embeddinggemma-300m',
        'dimension': 768,
        'description': 'Google EmbeddingGemma - Free, local, good quality',
        'type': 'local',
        'speed': 'medium'
    },
    'minilm': {
        'name': 'sentence-transformers/all-MiniLM-L6-v2',
        'dimension': 384,
        'description': 'Sentence Transformer MiniLM - Fast, smaller embeddings',
        'type': 'local',
        'speed': 'fast'
    },
    'mpnet': {
        'name': 'sentence-transformers/all-mpnet-base-v2',
        'dimension': 768,
        'description': 'Sentence Transformer MPNet - High quality',
        'type': 'local',
        'speed': 'medium'
    }
}


def display_available_models():
    """Display all available models"""
    print("\n" + "="*70)
    print("AVAILABLE EMBEDDING MODELS")
    print("="*70)

    for idx, (key, model) in enumerate(AVAILABLE_MODELS.items(), 1):
        print(f"\n{idx}. {key.upper()}")
        print(f"   Name: {model['name']}")
        print(f"   Dimension: {model['dimension']}")
        print(f"   Type: {model['type'].upper()}")
        print(f"   Speed: {model['speed'].upper()}")
        print(f"   Description: {model['description']}")


def select_models_interactive():
    """Interactive model selection"""
    display_available_models()

    print("\n" + "="*70)
    print("SELECT MODELS TO USE")
    print("="*70)
    print("Enter model numbers separated by commas (e.g., 1,2,3)")
    print("Or enter 'all' to use all local models")
    print("Or press Enter to use default (gemma)")

    choice = input("\nYour choice: ").strip().lower()

    model_keys = list(AVAILABLE_MODELS.keys())

    if choice == '' or choice == 'default':
        return ['gemma']
    elif choice == 'all':
        return list(AVAILABLE_MODELS.keys())
    else:
        try:
            indices = [int(x.strip()) for x in choice.split(',')]
            selected = [model_keys[i-1] for i in indices if 1 <= i <= len(model_keys)]
            return selected if selected else ['gemma']
        except:
            print("⚠️  Invalid input. Using default (gemma)")
            return ['gemma']


def create_embeddings_with_model(
    doc_files: list,
    model_key: str,
    text_percentages: list,
    storage_manager: EmbeddingStorageManager,
    reader: ReaderFactory
):
    """
    Create embeddings for all files with a specific model and text percentages

    Args:
        doc_files: List of document files to process (txt, pdf, json, md)
        model_key: Model key from AVAILABLE_MODELS
        text_percentages: List of text percentages (e.g., [1.0, 0.4])
        storage_manager: EmbeddingStorageManager instance
        reader: ReaderFactory instance

    Returns:
        Statistics dictionary
    """
    model_info = AVAILABLE_MODELS[model_key]
    model_name = model_info['name']

    print(f"\n" + "="*70)
    print(f"PROCESSING WITH MODEL: {model_key.upper()}")
    print(f"Model: {model_name}")
    print(f"Dimension: {model_info['dimension']}")
    print(f"Text percentages: {', '.join([f'{p*100:.0f}%' for p in text_percentages])}")
    print("="*70)

    # Statistics per percentage
    stats = {
        'model_key': model_key,
        'model_name': model_name,
        'total_files': len(doc_files),
        'percentages': {}
    }

    # Initialize stats for each percentage
    for pct in text_percentages:
        stats['percentages'][pct] = {
            'processed': 0,
            'skipped_no_page': 0,
            'skipped_read_error': 0,
            'failed': 0
        }

    # Process each file with each percentage
    for doc_file in tqdm(doc_files, desc=f"[{model_key.upper()}] Creating embeddings"):
        filename = doc_file.name

        try:
            # Step 1: Read file
            text = reader.read_file(doc_file)
            if not text or len(text.strip()) == 0:
                # Mark as read error for all percentages
                for pct in text_percentages:
                    stats['percentages'][pct]['skipped_read_error'] += 1
                continue

            # Step 2: Match with kbd_f_pages
            # Remove extension to get base name
            base_name = doc_file.stem  # Gets filename without extension

            # Try pattern match in page_unique_id
            page = storage_manager.page_manager.get_page_by_unique_id_pattern(base_name)

            if not page:
                # Try direct filename match
                page = storage_manager.page_manager.get_page_by_filename(filename)

            if not page:
                # Mark as no page match for all percentages
                for pct in text_percentages:
                    stats['percentages'][pct]['skipped_no_page'] += 1
                continue

            page_id = page['id']

            # Step 3: Process each percentage for this file
            for text_pct in text_percentages:
                try:
                    # Extract percentage of text
                    pct_text = TextProcessor.extract_percentage(text, text_pct)

                    # Truncate to max length
                    processed_text = TextProcessor.truncate_text(pct_text, max_chars=Config.MAX_TEXT_LENGTH)

                    # Step 4: Store embedding with text_percentage
                    # This automatically:
                    # - Creates/gets input_format record
                    # - Creates/gets embedding_model record
                    # - Generates embedding
                    # - Stores in page_embeddings_{dim} (dimension-specific table)
                    # - Stores in Milvus
                    # - Updates page_vector_catalog

                    # Determine format from file extension
                    file_ext = doc_file.suffix
                    format_name = file_ext[1:].upper()  # .txt -> TXT, .pdf -> PDF

                    result = storage_manager.store_embedding(
                        page_id=page_id,
                        text_content=processed_text,
                        model_name=model_name,
                        input_format_name=format_name,
                        format_extension=file_ext,
                        task_type='retrieval_document',
                        text_percentage=text_pct
                    )

                    stats['percentages'][text_pct]['processed'] += 1

                except Exception as e:
                    print(f"\n  ❌ {filename} ({text_pct*100:.0f}%): {str(e)}")
                    stats['percentages'][text_pct]['failed'] += 1

        except Exception as e:
            print(f"\n  ❌ {filename}: {str(e)}")
            # Mark as failed for all percentages
            for pct in text_percentages:
                stats['percentages'][pct]['failed'] += 1

    return stats


def print_model_stats(stats: dict):
    """Print statistics for a model"""
    print(f"\n📊 {stats['model_key'].upper()} Results:")
    print(f"   Model: {stats['model_name']}")

    # Print stats for each percentage
    for pct, pct_stats in stats['percentages'].items():
        print(f"\n   Text Percentage: {pct*100:.0f}%")
        print(f"      ✅ Processed: {pct_stats['processed']}")
        print(f"      ⚠️  Skipped (no page match): {pct_stats['skipped_no_page']}")
        print(f"      ⚠️  Skipped (read error): {pct_stats['skipped_read_error']}")
        print(f"      ❌ Failed: {pct_stats['failed']}")


def create_train_embeddings(selected_models: list = None, text_percentages: list = None):
    """
    Main training function - processes all txt files with selected models and text percentages

    Args:
        selected_models: List of model keys to use
        text_percentages: List of text percentages (default: [1.0])
    """
    if text_percentages is None:
        text_percentages = [1.0]

    print("\n" + "="*70)
    print("MULTI-MODEL EMBEDDING TRAINING")
    print("="*70)

    # Configuration
    train_folder = Path(__file__).parent / "data" / "train"

    print(f"\n📁 Training folder: {train_folder}")
    print(f"💻 Device: {Config.DEVICE}")
    print(f"📊 Text percentages: {', '.join([f'{p*100:.0f}%' for p in text_percentages])}")

    # Check folder exists
    if not train_folder.exists():
        print(f"\n❌ Training folder not found: {train_folder}")
        return

    # Get all supported files (txt, pdf, json, md)
    reader = ReaderFactory()
    supported_extensions = reader.get_supported_extensions()

    all_files = []
    for ext in supported_extensions:
        all_files.extend(list(train_folder.glob(f"*{ext}")))

    print(f"📄 Found {len(all_files)} document(s)")
    print(f"   Supported formats: {', '.join(supported_extensions)}")

    if len(all_files) == 0:
        print(f"⚠️  No supported files found")
        return

    # Select models
    if selected_models is None:
        selected_models = select_models_interactive()

    print(f"\n🤖 Selected models: {', '.join([m.upper() for m in selected_models])}")

    # Initialize
    print("\n🔧 Initializing storage manager...")
    reader = ReaderFactory()
    storage_manager = EmbeddingStorageManager()
    storage_manager.connect()

    # Process with each model
    all_stats = []

    for model_key in selected_models:
        if model_key not in AVAILABLE_MODELS:
            print(f"\n⚠️  Unknown model: {model_key}, skipping")
            continue

        try:
            stats = create_embeddings_with_model(
                doc_files=all_files,
                model_key=model_key,
                text_percentages=text_percentages,
                storage_manager=storage_manager,
                reader=reader
            )
            all_stats.append(stats)
        except Exception as e:
            print(f"\n❌ Error with model {model_key}: {e}")
            import traceback
            traceback.print_exc()

    # Calculate similarities if multiple percentages
    if text_percentages and len(text_percentages) > 1:
        print("\n" + "="*70)
        print("CALCULATING COSINE SIMILARITIES")
        print("="*70)

        for model_key in selected_models:
            if model_key not in AVAILABLE_MODELS:
                continue

            model_info = AVAILABLE_MODELS[model_key]
            model_name = model_info['name']

            print(f"\n🔬 Model: {model_key.upper()}")

            # Calculate percentage similarities (e.g., 100% vs 40%)
            for i, pct1 in enumerate(text_percentages):
                for pct2 in text_percentages[i+1:]:
                    try:
                        storage_manager.calculate_percentage_similarities(
                            model_name=model_name,
                            input_format_name='TXT',
                            percentage_1=pct1,
                            percentage_2=pct2
                        )
                    except Exception as e:
                        print(f"  ❌ Error calculating percentage similarities: {e}")

            # Calculate page-to-page similarities for each percentage
            for pct in text_percentages:
                try:
                    storage_manager.calculate_page_similarities(
                        model_name=model_name,
                        input_format_name='TXT',
                        text_percentage=pct
                    )
                except Exception as e:
                    print(f"  ❌ Error calculating page similarities for {pct*100:.0f}%: {e}")

    # Disconnect
    storage_manager.disconnect()

    # Print summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)

    for stats in all_stats:
        print_model_stats(stats)

    # Calculate total embeddings (sum across all models and percentages)
    total_processed = 0
    for stats in all_stats:
        for pct_stats in stats['percentages'].values():
            total_processed += pct_stats['processed']

    print(f"\n✅ Total embeddings created: {total_processed}")

    if total_processed > 0:
        print(f"\n💾 Data stored in:")
        print(f"   - PostgreSQL: input_formats, embedding_models, page_embeddings_*, page_vector_catalog")
        print(f"   - Milvus: embeddings_384, embeddings_768 (dimension-specific collections)")

        if text_percentages and len(text_percentages) > 1:
            print(f"\n📊 Similarity matrices stored in:")
            print(f"   - embedding_percentage_similarity (text percentage comparisons)")
            print(f"   - embedding_page_similarity (page-to-page comparisons)")

        print(f"\n💡 Next steps:")
        print(f"   1. View Milvus: python view_milvus.py")
        print(f"   2. Run classifier: python first_following_classifier.py")
        print(f"   3. Compare models: Check results in database")

        if text_percentages and len(text_percentages) > 1:
            print(f"   4. Analyze similarities: Query embedding_percentage_similarity & embedding_page_similarity tables")


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Create embeddings from training documents using multiple models'
    )
    parser.add_argument(
        '--model',
        type=str,
        help='Model to use (gemma, minilm, mpnet)'
    )
    parser.add_argument(
        '--all',
        action='store_true',
        help='Use all local models'
    )
    parser.add_argument(
        '--list',
        action='store_true',
        help='List available models and exit'
    )
    parser.add_argument(
        '--percentages',
        type=str,
        default='1.0',
        help='Text percentages to use, comma-separated (e.g., 1.0,0.4 for 100%% and 40%%)'
    )

    return parser.parse_args()


def main():
    """Main entry point"""
    args = parse_args()

    # List models and exit
    if args.list:
        display_available_models()
        return

    # Determine selected models
    selected_models = None
    if args.all:
        selected_models = list(AVAILABLE_MODELS.keys())
        print(f"Using all models: {', '.join([m.upper() for m in selected_models])}")
    elif args.model:
        if args.model in AVAILABLE_MODELS:
            selected_models = [args.model]
        else:
            print(f"❌ Unknown model: {args.model}")
            print("Available models:", ', '.join(AVAILABLE_MODELS.keys()))
            return

    # Parse text percentages
    text_percentages = None
    if args.percentages:
        try:
            text_percentages = [float(p.strip()) for p in args.percentages.split(',')]
            # Validate percentages
            for pct in text_percentages:
                if pct <= 0 or pct > 1.0:
                    print(f"❌ Invalid percentage: {pct}. Must be between 0 and 1.0")
                    return
        except ValueError:
            print(f"❌ Invalid percentages format: {args.percentages}")
            print("Expected format: 1.0,0.4 (comma-separated decimals)")
            return

    try:
        create_train_embeddings(selected_models, text_percentages)
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
