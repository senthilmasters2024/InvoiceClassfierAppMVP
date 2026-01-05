"""
Cleanup All Embeddings - Fresh Start
Deletes all embedding data from PostgreSQL and Milvus
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from storage.database_manager import DatabaseManager
from storage.milvus_manager import MilvusManager


def cleanup_postgresql(db: DatabaseManager):
    """Clean up all embedding data from PostgreSQL"""
    print("\n" + "="*70)
    print("CLEANING POSTGRESQL")
    print("="*70)

    tables_to_clean = [
        'page_vector_catalog',
        'page_embeddings_384',
        'page_embeddings_768',
        'page_embeddings_1536',
        'page_embeddings_3072',
        'embedding_models',
        'input_formats'
    ]

    for table in tables_to_clean:
        try:
            count_before = db.get_table_count(table)
            print(f"\n🗑️  Cleaning {table} ({count_before} records)...")
            db.execute_update(f"TRUNCATE TABLE {table} CASCADE")
            count_after = db.get_table_count(table)
            print(f"   ✅ Deleted {count_before} records")
        except Exception as e:
            print(f"   ⚠️  {table}: {e}")


def cleanup_milvus(milvus: MilvusManager):
    """Clean up all collections from Milvus"""
    print("\n" + "="*70)
    print("CLEANING MILVUS")
    print("="*70)

    try:
        collections = milvus.list_collections()
        print(f"\n📂 Found {len(collections)} collection(s)")

        for collection_name in collections:
            try:
                stats = milvus.get_collection_stats(collection_name)
                count = stats.get('num_entities', 0)
                print(f"\n🗑️  Dropping {collection_name} ({count} vectors)...")

                # Drop the collection
                from pymilvus import utility
                utility.drop_collection(collection_name)
                print(f"   ✅ Collection dropped")
            except Exception as e:
                print(f"   ⚠️  {collection_name}: {e}")

    except Exception as e:
        print(f"\n⚠️  Milvus cleanup error: {e}")


def verify_cleanup(db: DatabaseManager, milvus: MilvusManager):
    """Verify everything is cleaned up"""
    print("\n" + "="*70)
    print("VERIFICATION")
    print("="*70)

    # Check PostgreSQL
    print("\n📊 PostgreSQL table counts:")
    tables = [
        'page_vector_catalog',
        'page_embeddings_384',
        'page_embeddings_768',
        'page_embeddings_1536',
        'page_embeddings_3072',
        'embedding_models',
        'input_formats'
    ]

    all_empty = True
    for table in tables:
        try:
            count = db.get_table_count(table)
            status = "✅" if count == 0 else "⚠️"
            print(f"   {status} {table}: {count} records")
            if count > 0:
                all_empty = False
        except:
            pass

    # Check Milvus
    print("\n📊 Milvus collections:")
    collections = milvus.list_collections()
    if len(collections) == 0:
        print("   ✅ No collections found")
    else:
        print(f"   ⚠️  {len(collections)} collection(s) still exist:")
        for coll in collections:
            print(f"      - {coll}")
        all_empty = False

    return all_empty


def main():
    """Main cleanup function"""
    print("\n" + "="*70)
    print("⚠️  CLEANUP ALL EMBEDDINGS - FRESH START")
    print("="*70)
    print("\nThis will DELETE ALL embedding data from:")
    print("  - PostgreSQL tables (embeddings, models, formats)")
    print("  - Milvus collections (all vectors)")
    print("\n⚠️  This action cannot be undone!")

    response = input("\nAre you sure you want to continue? (yes/no): ").strip().lower()

    if response != 'yes':
        print("\n❌ Cleanup cancelled")
        return

    db = DatabaseManager()
    milvus = MilvusManager()

    try:
        # Connect
        db.connect()
        milvus.connect()

        # Clean PostgreSQL
        cleanup_postgresql(db)

        # Clean Milvus
        cleanup_milvus(milvus)

        # Verify
        all_clean = verify_cleanup(db, milvus)

        # Disconnect
        db.disconnect()
        milvus.disconnect()

        # Final message
        print("\n" + "="*70)
        if all_clean:
            print("✅ CLEANUP COMPLETE - READY FOR FRESH START!")
        else:
            print("⚠️  CLEANUP COMPLETE - SOME DATA MAY REMAIN")
        print("="*70)

        if all_clean:
            print("\n🚀 Ready to train fresh:")
            print("   python create_embeddings.py --all")
            print("\nOr train specific model:")
            print("   python create_embeddings.py --model gemma")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
