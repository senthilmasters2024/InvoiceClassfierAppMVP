"""
Migrate Milvus Collections - Add page_unique_id and text_percentage fields
This script drops existing collections and recreates them with the new schema
"""
import sys
from pathlib import Path
import argparse

sys.path.insert(0, str(Path(__file__).parent))

from storage.milvus_manager import MilvusManager
from pymilvus import utility


def migrate_milvus(skip_confirm=False):
    """Drop old collections and prepare for new schema"""
    print("\n" + "="*70)
    print("MILVUS MIGRATION - Add page_unique_id and text_percentage")
    print("="*70)
    print("\nThis will:")
    print("  1. Drop all existing embedding collections")
    print("  2. New collections will be created automatically with new schema")
    print("  3. You'll need to re-run create_embeddings.py to repopulate data")

    if not skip_confirm:
        input("\nPress ENTER to continue or CTRL+C to cancel...")

    milvus = MilvusManager()

    try:
        milvus.connect()

        # List existing collections
        collections = milvus.list_collections()
        embedding_collections = [c for c in collections if c.startswith('embeddings_')]

        if not embedding_collections:
            print("\n⚠️  No embedding collections found. Nothing to migrate.")
            return

        print(f"\n📋 Found {len(embedding_collections)} embedding collection(s):")
        for coll in embedding_collections:
            stats = milvus.get_collection_stats(coll)
            print(f"   - {coll}: {stats.get('num_entities', 0)} vectors")

        # Drop each collection
        print(f"\n🗑️  Dropping old collections...")
        for coll_name in embedding_collections:
            try:
                utility.drop_collection(coll_name)
                print(f"   ✅ Dropped {coll_name}")
            except Exception as e:
                print(f"   ❌ Failed to drop {coll_name}: {e}")

        # Verify dropped
        collections_after = milvus.list_collections()
        embedding_collections_after = [c for c in collections_after if c.startswith('embeddings_')]

        print("\n" + "="*70)
        print("✅ MIGRATION COMPLETE!")
        print("="*70)

        if len(embedding_collections_after) == 0:
            print("\n✅ All embedding collections dropped successfully")
        else:
            print(f"\n⚠️  {len(embedding_collections_after)} collections still exist:")
            for coll in embedding_collections_after:
                print(f"   - {coll}")

        print("\n💡 Next steps:")
        print("   1. Re-run embeddings creation:")
        print("      python create_embeddings.py --model gemma")
        print("\n   2. New collections will be created with updated schema:")
        print("      - page_id")
        print("      - page_unique_id (NEW)")
        print("      - input_format_id")
        print("      - embedding_model_id")
        print("      - text_percentage (NEW)")

        milvus.disconnect()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Migrate Milvus collections')
    parser.add_argument('--yes', action='store_true', help='Skip confirmation prompt')
    args = parser.parse_args()

    migrate_milvus(skip_confirm=args.yes)
