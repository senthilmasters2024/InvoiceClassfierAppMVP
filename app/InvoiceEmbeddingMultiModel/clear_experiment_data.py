"""
Clear Experiment Data - Remove all experiment records and embeddings

This script clears:
1. ff_experiments - Experiment results
2. ff_predictions - Individual predictions
3. page_embeddings_* - Embedding records for all dimensions
4. embedding_percentage_similarity - Percentage comparison data
5. embedding_page_similarity - Page-to-page similarity data
6. Milvus collections - Vector embeddings

NOTE: This keeps input_formats and embedding_models intact
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from storage.embedding_storage import EmbeddingStorageManager


def clear_experiment_data(confirm: bool = False):
    """Clear all experiment data"""
    print("\n" + "="*70)
    print("⚠️  CLEAR EXPERIMENT DATA - THIS WILL DELETE ALL RECORDS")
    print("="*70)

    if not confirm:
        print("\n⚠️  WARNING: This will delete:")
        print("   1. All experiment results (ff_experiments)")
        print("   2. All prediction records (ff_predictions)")
        print("   3. All embedding records (page_embeddings_*)")
        print("   4. All similarity calculations")
        print("   5. All Milvus vector collections")
        print("\n   Input formats and embedding models will be preserved")

        response = input("\n❓ Type 'YES' to confirm deletion: ")
        if response != 'YES':
            print("\n❌ Cancelled")
            return

    storage_manager = EmbeddingStorageManager()

    try:
        storage_manager.connect()
        db = storage_manager.db
        milvus = storage_manager.milvus

        # 1. Clear ff_predictions first (foreign key constraint)
        print("\n🗑️  Clearing ff_predictions...")
        deleted = db.execute_update("DELETE FROM ff_predictions")
        count = db.get_table_count('ff_predictions')
        print(f"   ✅ Cleared (remaining: {count})")

        # 2. Clear ff_experiments
        print("\n🗑️  Clearing ff_experiments...")
        deleted = db.execute_update("DELETE FROM ff_experiments")
        count = db.get_table_count('ff_experiments')
        print(f"   ✅ Cleared (remaining: {count})")

        # 3. Clear similarity tables
        similarity_tables = [
            'embedding_percentage_similarity',
            'embedding_page_similarity'
        ]

        for table in similarity_tables:
            print(f"\n🗑️  Clearing {table}...")
            try:
                deleted = db.execute_update(f"DELETE FROM {table}")
                count = db.get_table_count(table)
                print(f"   ✅ Cleared (remaining: {count})")
            except Exception as e:
                print(f"   ⚠️  Table might not exist: {e}")

        # 4. Clear page_embeddings tables for all dimensions
        embedding_dimensions = [384, 768, 1536, 3072]

        for dim in embedding_dimensions:
            table_name = f"page_embeddings_{dim}"
            print(f"\n🗑️  Clearing {table_name}...")
            try:
                deleted = db.execute_update(f"DELETE FROM {table_name}")
                count = db.get_table_count(table_name)
                print(f"   ✅ Cleared (remaining: {count})")
            except Exception as e:
                print(f"   ⚠️  Table might not exist: {e}")

        # 5. Clear Milvus collections
        print("\n🗑️  Clearing Milvus collections...")

        from pymilvus import utility

        for dim in embedding_dimensions:
            collection_name = f"embeddings_{dim}"
            try:
                if utility.has_collection(collection_name):
                    collection = milvus.get_collection(collection_name)
                    print(f"   🗑️  Clearing {collection_name}...")

                    # Drop and recreate collection
                    collection.drop()
                    print(f"   ✅ Dropped {collection_name}")

                    # Recreate empty collection
                    milvus.create_embedding_collection(dim)
                    print(f"   ✅ Recreated empty {collection_name}")
                else:
                    print(f"   ℹ️  Collection {collection_name} doesn't exist (skipping)")
            except Exception as e:
                print(f"   ⚠️  Error clearing {collection_name}: {e}")
                import traceback
                traceback.print_exc()

        print("\n" + "="*70)
        print("✅ ALL EXPERIMENT DATA CLEARED!")
        print("="*70)

        print("\n📋 Summary:")
        print("   ✅ Experiments: Cleared")
        print("   ✅ Predictions: Cleared")
        print("   ✅ Embeddings (PostgreSQL): Cleared")
        print("   ✅ Embeddings (Milvus): Cleared")
        print("   ✅ Similarity data: Cleared")

        print("\n💡 Metadata preserved:")
        print("   ✅ input_formats table")
        print("   ✅ embedding_models table")

        print("\n🚀 Ready to recreate embeddings and run experiments:")
        print("   1. python create_embeddings.py --model gemma")
        print("   2. python run_page_nr_classification.py")

        storage_manager.disconnect()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Clear all experiment data')
    parser.add_argument('--yes', action='store_true',
                       help='Skip confirmation prompt')
    args = parser.parse_args()

    clear_experiment_data(confirm=args.yes)
