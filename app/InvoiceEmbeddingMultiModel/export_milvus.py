"""
Export Milvus Collections to Files
Allows sharing vector embeddings with other users
"""
import sys
import json
import pickle
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from storage.milvus_manager import MilvusManager

# Export directory
EXPORT_DIR = Path(__file__).parent.parent.parent / "milvus_export"


def export_collection(collection_name: str, output_dir: Path):
    """
    Export a Milvus collection to JSON and pickle files

    Args:
        collection_name: Name of the collection (e.g., "embeddings_768")
        output_dir: Directory to save export files
    """
    print(f"\n{'='*70}")
    print(f"EXPORTING COLLECTION: {collection_name}")
    print(f"{'='*70}")

    milvus = MilvusManager()
    milvus.connect()

    try:
        # Get collection
        collection = milvus.get_collection(collection_name)

        if not collection:
            print(f"❌ Collection '{collection_name}' not found")
            return

        # Load collection
        collection.load()

        # Get collection stats
        stats = collection.num_entities
        print(f"\n📊 Collection stats:")
        print(f"   Total entities: {stats}")

        # Query all data
        print(f"\n📥 Retrieving all vectors...")

        results = collection.query(
            expr="",  # Empty expr gets all
            output_fields=["page_id", "page_unique_id", "input_format_id",
                          "embedding_model_id", "text_percentage", "embedding"],
            limit=100000  # Adjust if you have more vectors
        )

        print(f"   ✅ Retrieved {len(results)} vectors")

        # Prepare export data
        export_data = {
            'collection_name': collection_name,
            'total_vectors': len(results),
            'schema': {
                'dimension': collection.schema.fields[-1].params.get('dim', 'unknown'),
                'fields': [
                    {
                        'name': field.name,
                        'type': str(field.dtype),
                        'params': field.params
                    }
                    for field in collection.schema.fields
                ]
            },
            'vectors': []
        }

        print(f"\n💾 Preparing export files...")

        for result in tqdm(results, desc="Processing vectors"):
            export_data['vectors'].append({
                'page_id': int(result.get('page_id', 0)),
                'page_unique_id': result.get('page_unique_id', ''),
                'input_format_id': int(result.get('input_format_id', 0)),
                'embedding_model_id': int(result.get('embedding_model_id', 0)),
                'text_percentage': float(result.get('text_percentage', 1.0)),
                'embedding': result.get('embedding', [])
            })

        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save metadata (without embeddings) as JSON
        metadata_file = output_dir / f"{collection_name}_metadata.json"
        metadata = {
            'collection_name': export_data['collection_name'],
            'total_vectors': export_data['total_vectors'],
            'schema': export_data['schema'],
            'vectors': [
                {k: v for k, v in vec.items() if k != 'embedding'}
                for vec in export_data['vectors']
            ]
        }

        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"\n   ✅ Metadata saved: {metadata_file}")
        print(f"      Size: {metadata_file.stat().st_size / 1024 / 1024:.2f} MB")

        # Save full data (with embeddings) as pickle
        pickle_file = output_dir / f"{collection_name}_full.pkl"

        with open(pickle_file, 'wb') as f:
            pickle.dump(export_data, f, protocol=pickle.HIGHEST_PROTOCOL)

        print(f"   ✅ Full data saved: {pickle_file}")
        print(f"      Size: {pickle_file.stat().st_size / 1024 / 1024:.2f} MB")

        # Create import instructions
        readme_file = output_dir / "README_IMPORT.txt"
        with open(readme_file, 'w') as f:
            f.write(f"""
MILVUS COLLECTION EXPORT: {collection_name}
{'='*70}

Export Date: {export_data['total_vectors']} vectors exported
Collection: {collection_name}
Dimension: {export_data['schema']['dimension']}

FILES:
1. {collection_name}_metadata.json - Metadata (human-readable)
2. {collection_name}_full.pkl - Full data with embeddings (for import)

TO IMPORT ON ANOTHER MACHINE:
1. Copy all files from this folder to the target machine
2. Install required packages:
   pip install pymilvus psycopg2-binary

3. Run import script:
   python import_milvus.py --file {collection_name}_full.pkl

REQUIREMENTS:
- Milvus server running on target machine (localhost:19530)
- PostgreSQL with same schema (for page_id references)
""")

        print(f"   ✅ Instructions saved: {readme_file}")

        print(f"\n{'='*70}")
        print(f"✅ EXPORT COMPLETE!")
        print(f"{'='*70}")
        print(f"\n📁 Export location: {output_dir}")
        print(f"\nTo share with others:")
        print(f"1. Zip the folder: {output_dir}")
        print(f"2. Share the zip file")
        print(f"3. Recipient runs: python import_milvus.py --file {collection_name}_full.pkl")

    except Exception as e:
        print(f"\n❌ Export failed: {e}")
        import traceback
        traceback.print_exc()

    finally:
        milvus.disconnect()


def export_all_collections():
    """Export all collections"""
    print("\n" + "="*70)
    print("EXPORT ALL MILVUS COLLECTIONS")
    print("="*70)

    milvus = MilvusManager()
    milvus.connect()

    try:
        # List all collections
        collections = milvus.client.list_collections()

        print(f"\n📋 Found {len(collections)} collection(s):")
        for col in collections:
            print(f"   - {col}")

        milvus.disconnect()

        # Export each collection
        for collection_name in collections:
            export_collection(collection_name, EXPORT_DIR / collection_name)

        print("\n" + "="*70)
        print("✅ ALL EXPORTS COMPLETE!")
        print("="*70)
        print(f"\n📦 Export directory: {EXPORT_DIR}")
        print(f"\nTo share:")
        print(f"   Zip the folder and share: {EXPORT_DIR}")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        milvus.disconnect()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Export Milvus collections')
    parser.add_argument('--collection', type=str, help='Specific collection name')
    parser.add_argument('--all', action='store_true', help='Export all collections')
    args = parser.parse_args()

    if args.collection:
        export_collection(args.collection, EXPORT_DIR / args.collection)
    elif args.all:
        export_all_collections()
    else:
        # Default: export all
        export_all_collections()
