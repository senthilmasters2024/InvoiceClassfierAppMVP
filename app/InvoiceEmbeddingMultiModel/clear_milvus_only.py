"""
Clear Milvus Collections Only

This script clears only Milvus vector collections, keeping PostgreSQL data intact.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from storage.embedding_storage import EmbeddingStorageManager
from pymilvus import utility


def clear_milvus_collections():
    """Clear all Milvus vector collections"""
    print("\n" + "="*70)
    print("🗑️  CLEAR MILVUS COLLECTIONS ONLY")
    print("="*70)

    storage_manager = EmbeddingStorageManager()

    try:
        storage_manager.connect()
        milvus = storage_manager.milvus

        embedding_dimensions = [384, 768, 1536, 3072]

        print("\n🗑️  Clearing Milvus collections...")

        for dim in embedding_dimensions:
            collection_name = f"embeddings_{dim}"
            try:
                if utility.has_collection(collection_name):
                    collection = milvus.get_collection(collection_name)

                    # Get count before deletion
                    collection.load()
                    count_before = collection.num_entities

                    print(f"   🗑️  Clearing {collection_name} ({count_before} vectors)...")

                    # Drop and recreate collection
                    collection.drop()
                    print(f"      ✅ Dropped collection")

                    # Recreate empty collection
                    milvus.create_embedding_collection(dim)
                    print(f"      ✅ Recreated empty collection")
                else:
                    print(f"   ℹ️  Collection {collection_name} doesn't exist (skipping)")
            except Exception as e:
                print(f"   ⚠️  Error clearing {collection_name}: {e}")
                import traceback
                traceback.print_exc()

        print("\n" + "="*70)
        print("✅ MILVUS COLLECTIONS CLEARED!")
        print("="*70)

        print("\n📋 Summary:")
        print("   ✅ Milvus collections: Cleared and recreated")
        print("   ✅ PostgreSQL data: Preserved")

        print("\n🚀 Next step:")
        print("   python create_embeddings.py --model gemma")

        storage_manager.disconnect()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    clear_milvus_collections()
