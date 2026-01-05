"""
Import Milvus Collections from Exported Files
Restores vector embeddings on another machine
"""
import sys
import pickle
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from storage.milvus_manager import MilvusManager


def import_collection(pickle_file: Path, drop_existing: bool = False):
    """
    Import a Milvus collection from exported pickle file

    Args:
        pickle_file: Path to exported .pkl file
        drop_existing: Whether to drop existing collection with same name
    """
    print(f"\n{'='*70}")
    print(f"IMPORTING COLLECTION FROM: {pickle_file}")
    print(f"{'='*70}")

    if not pickle_file.exists():
        print(f"❌ File not found: {pickle_file}")
        return

    # Load export data
    print(f"\n📥 Loading export file...")
    with open(pickle_file, 'rb') as f:
        export_data = pickle.load(f)

    collection_name = export_data['collection_name']
    total_vectors = export_data['total_vectors']
    dimension = export_data['schema']['dimension']

    print(f"   ✅ Loaded export data:")
    print(f"      Collection: {collection_name}")
    print(f"      Total vectors: {total_vectors}")
    print(f"      Dimension: {dimension}")

    # Connect to Milvus
    print(f"\n🔌 Connecting to Milvus...")
    milvus = MilvusManager()
    milvus.connect()

    try:
        # Check if collection exists
        existing_collection = milvus.get_collection(collection_name)

        if existing_collection:
            if drop_existing:
                print(f"\n⚠️  Collection '{collection_name}' exists - dropping...")
                milvus.client.drop_collection(collection_name)
                print(f"   ✅ Dropped existing collection")
            else:
                print(f"\n❌ Collection '{collection_name}' already exists!")
                print(f"   Use --drop-existing to replace it")
                return

        # Create collection
        print(f"\n🔧 Creating collection '{collection_name}'...")
        milvus.create_collection(collection_name, dimension)
        print(f"   ✅ Collection created")

        # Get collection
        collection = milvus.get_collection(collection_name)

        # Insert vectors in batches
        batch_size = 100
        total_batches = (total_vectors + batch_size - 1) // batch_size

        print(f"\n💾 Inserting {total_vectors} vectors (batch size: {batch_size})...")

        for batch_idx in tqdm(range(total_batches), desc="Importing vectors"):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, total_vectors)

            batch_vectors = export_data['vectors'][start_idx:end_idx]

            # Prepare data for insertion
            page_ids = [v['page_id'] for v in batch_vectors]
            page_unique_ids = [v['page_unique_id'] for v in batch_vectors]
            input_format_ids = [v['input_format_id'] for v in batch_vectors]
            embedding_model_ids = [v['embedding_model_id'] for v in batch_vectors]
            text_percentages = [v['text_percentage'] for v in batch_vectors]
            embeddings = [v['embedding'] for v in batch_vectors]

            # Insert batch
            milvus.insert_vectors(
                collection_name=collection_name,
                embeddings=embeddings,
                page_ids=page_ids,
                page_unique_ids=page_unique_ids,
                input_format_ids=input_format_ids,
                embedding_model_ids=embedding_model_ids,
                text_percentages=text_percentages
            )

        # Flush to ensure data is persisted
        print(f"\n💾 Flushing collection...")
        collection.flush()

        # Create index
        print(f"\n🔧 Creating index...")
        index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 128}
        }
        collection.create_index(field_name="embedding", index_params=index_params)
        print(f"   ✅ Index created")

        # Load collection
        collection.load()

        # Verify
        final_count = collection.num_entities
        print(f"\n✅ Import complete!")
        print(f"   Expected: {total_vectors} vectors")
        print(f"   Imported: {final_count} vectors")

        if final_count == total_vectors:
            print(f"   ✅ All vectors imported successfully!")
        else:
            print(f"   ⚠️  Count mismatch!")

    except Exception as e:
        print(f"\n❌ Import failed: {e}")
        import traceback
        traceback.print_exc()

    finally:
        milvus.disconnect()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Import Milvus collections')
    parser.add_argument('--file', type=str, required=True,
                        help='Path to exported .pkl file')
    parser.add_argument('--drop-existing', action='store_true',
                        help='Drop existing collection if it exists')
    args = parser.parse_args()

    pickle_file = Path(args.file)
    import_collection(pickle_file, drop_existing=args.drop_existing)
