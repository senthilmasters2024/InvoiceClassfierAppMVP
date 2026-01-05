"""
View and Explore Milvus Vector Database
Run this to see what's stored in your Milvus instance
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from storage.milvus_manager import MilvusManager
from utils.config import Config
from tabulate import tabulate


def check_milvus_connection():
    """Check if Milvus is running and accessible"""
    print("\n" + "="*70)
    print("CHECKING MILVUS CONNECTION")
    print("="*70)

    config = Config.MILVUS_CONFIG
    print(f"\n📍 Milvus Configuration:")
    print(f"   Host: {config['host']}")
    print(f"   Port: {config['port']}")

    try:
        with MilvusManager() as milvus:
            if milvus.test_connection():
                print("\n✅ Successfully connected to Milvus!")
                return milvus
            else:
                print("\n❌ Connection test failed")
                return None
    except Exception as e:
        print(f"\n❌ Failed to connect: {e}")
        print("\n💡 Is Milvus running? Start it with:")
        print("   docker run -d --name milvus-standalone -p 19530:19530 milvusdb/milvus:latest")
        return None


def list_all_collections(milvus):
    """List all collections in Milvus"""
    print("\n" + "="*70)
    print("COLLECTIONS IN MILVUS")
    print("="*70)

    collections = milvus.list_collections()

    if not collections:
        print("\n⚠️  No collections found")
        return []

    print(f"\n📂 Found {len(collections)} collection(s):")

    collection_data = []
    for coll_name in collections:
        stats = milvus.get_collection_stats(coll_name)
        collection_data.append([
            coll_name,
            stats.get('num_entities', 0),
            stats.get('description', 'N/A')
        ])

    print("\n" + tabulate(
        collection_data,
        headers=['Collection Name', 'Number of Vectors', 'Description'],
        tablefmt='grid'
    ))

    return collections


def view_collection_details(milvus, collection_name):
    """View detailed information about a collection"""
    print("\n" + "="*70)
    print(f"COLLECTION DETAILS: {collection_name}")
    print("="*70)

    collection = milvus.get_collection(collection_name)
    if not collection:
        print(f"\n❌ Collection '{collection_name}' not found")
        return

    # Load collection to view schema
    collection.load()

    print(f"\n📊 Schema Information:")
    print(f"   Collection Name: {collection.name}")
    print(f"   Description: {collection.description}")
    print(f"   Number of Entities: {collection.num_entities}")

    print(f"\n📋 Fields:")
    schema_data = []
    for field in collection.schema.fields:
        field_info = [
            field.name,
            str(field.dtype),
            "Primary" if field.is_primary else "Regular",
            f"Auto ID: {field.auto_id}" if hasattr(field, 'auto_id') else ""
        ]
        schema_data.append(field_info)

    print("\n" + tabulate(
        schema_data,
        headers=['Field Name', 'Data Type', 'Role', 'Options'],
        tablefmt='grid'
    ))

    # Show sample data if available
    if collection.num_entities > 0:
        print(f"\n📄 Sample Data (first 5 records):")
        try:
            # Query first 5 entities
            results = collection.query(
                expr="id >= 0",
                output_fields=["id", "page_id", "input_format_id", "embedding_model_id"],
                limit=5
            )

            if results:
                sample_data = []
                for result in results:
                    sample_data.append([
                        result.get('id'),
                        result.get('page_id'),
                        result.get('input_format_id'),
                        result.get('embedding_model_id')
                    ])

                print("\n" + tabulate(
                    sample_data,
                    headers=['Vector ID', 'Page ID', 'Input Format', 'Embedding Model'],
                    tablefmt='grid'
                ))
            else:
                print("   No data returned")
        except Exception as e:
            print(f"   ⚠️  Could not fetch sample data: {e}")


def view_collection_statistics(milvus, collection_name):
    """Show statistics about a collection"""
    print("\n" + "="*70)
    print(f"STATISTICS: {collection_name}")
    print("="*70)

    collection = milvus.get_collection(collection_name)
    if not collection:
        print(f"\n❌ Collection '{collection_name}' not found")
        return

    collection.load()

    # Get statistics by input format
    try:
        print("\n📊 Vectors by Input Format:")
        for format_id in [1, 2, 3, 4]:
            count = collection.query(
                expr=f"input_format_id == {format_id}",
                output_fields=["id"],
            )
            format_names = {1: "TXT", 2: "MD", 3: "JSON (ABC)", 4: "JSON (DEF)"}
            print(f"   Format {format_id} ({format_names.get(format_id, 'Unknown')}): {len(count)} vectors")

        # Get statistics by page
        print("\n📊 Vectors by Page:")
        results = collection.query(
            expr="page_id >= 0",
            output_fields=["page_id"],
        )

        if results:
            page_counts = {}
            for result in results:
                page_id = result.get('page_id')
                page_counts[page_id] = page_counts.get(page_id, 0) + 1

            print(f"   Total unique pages: {len(page_counts)}")
            print(f"   Average vectors per page: {sum(page_counts.values()) / len(page_counts):.2f}")

            # Show top 5 pages
            top_pages = sorted(page_counts.items(), key=lambda x: x[1], reverse=True)[:5]
            print(f"\n   Top 5 pages by vector count:")
            for page_id, count in top_pages:
                print(f"      Page {page_id}: {count} vectors")

    except Exception as e:
        print(f"\n⚠️  Could not fetch statistics: {e}")


def interactive_menu(milvus):
    """Interactive menu for exploring Milvus"""
    while True:
        print("\n" + "="*70)
        print("MILVUS EXPLORER - MENU")
        print("="*70)
        print("\n1. List all collections")
        print("2. View collection details")
        print("3. View collection statistics")
        print("4. Test vector search")
        print("5. Exit")

        choice = input("\nEnter your choice (1-5): ").strip()

        if choice == '1':
            list_all_collections(milvus)

        elif choice == '2':
            collections = milvus.list_collections()
            if collections:
                print(f"\nAvailable collections: {', '.join(collections)}")
                coll_name = input("Enter collection name: ").strip()
                if coll_name in collections:
                    view_collection_details(milvus, coll_name)
                else:
                    print(f"❌ Collection '{coll_name}' not found")
            else:
                print("\n⚠️  No collections available")

        elif choice == '3':
            collections = milvus.list_collections()
            if collections:
                print(f"\nAvailable collections: {', '.join(collections)}")
                coll_name = input("Enter collection name: ").strip()
                if coll_name in collections:
                    view_collection_statistics(milvus, coll_name)
                else:
                    print(f"❌ Collection '{coll_name}' not found")
            else:
                print("\n⚠️  No collections available")

        elif choice == '4':
            collections = milvus.list_collections()
            if collections:
                print(f"\nAvailable collections: {', '.join(collections)}")
                coll_name = input("Enter collection name: ").strip()
                if coll_name in collections:
                    test_vector_search(milvus, coll_name)
                else:
                    print(f"❌ Collection '{coll_name}' not found")
            else:
                print("\n⚠️  No collections available")

        elif choice == '5':
            print("\n👋 Goodbye!")
            break

        else:
            print("\n❌ Invalid choice. Please enter 1-5")


def test_vector_search(milvus, collection_name):
    """Test vector search functionality"""
    print("\n" + "="*70)
    print(f"TEST VECTOR SEARCH: {collection_name}")
    print("="*70)

    collection = milvus.get_collection(collection_name)
    if not collection:
        print(f"\n❌ Collection '{collection_name}' not found")
        return

    collection.load()

    # Get a random vector from the collection to use as query
    try:
        results = collection.query(
            expr="id >= 0",
            output_fields=["id", "page_id"],
            limit=1
        )

        if not results:
            print("⚠️  Collection is empty, cannot test search")
            return

        sample_id = results[0]['id']
        print(f"\n🔍 Using vector ID {sample_id} as query (should find itself as top result)")

        # Get the actual vector
        vector_results = collection.query(
            expr=f"id == {sample_id}",
            output_fields=["id", "page_id", "input_format_id", "embedding_model_id"],
        )

        if vector_results:
            import numpy as np

            # Create a dummy query (since we can't retrieve the actual vector easily)
            # Get dimension from schema
            dimension = None
            for field in collection.schema.fields:
                if field.name == "embedding":
                    dimension = field.params.get('dim')
                    break

            if dimension:
                print(f"\n   Vector dimension: {dimension}")
                print(f"   Note: Using a random vector for demo. In practice, use embeddings from your model.")

                # Create random query vector
                query_vector = np.random.randn(dimension).astype(np.float32)
                query_vector = query_vector / np.linalg.norm(query_vector)  # Normalize

                # Search
                search_results = milvus.search_vectors(
                    collection_name=collection_name,
                    query_vector=query_vector,
                    top_k=5
                )

                print(f"\n📊 Top 5 Search Results:")
                result_data = []
                for i, result in enumerate(search_results, 1):
                    result_data.append([
                        i,
                        result['milvus_id'],
                        result['page_id'],
                        result['input_format_id'],
                        f"{result['distance']:.4f}"
                    ])

                print("\n" + tabulate(
                    result_data,
                    headers=['Rank', 'Vector ID', 'Page ID', 'Format', 'Similarity'],
                    tablefmt='grid'
                ))

    except Exception as e:
        print(f"\n❌ Search test failed: {e}")


def main():
    """Main function"""
    print("\n" + "="*70)
    print("MILVUS VECTOR DATABASE EXPLORER")
    print("="*70)

    # Check connection
    milvus = check_milvus_connection()

    if not milvus:
        print("\n❌ Cannot connect to Milvus. Please ensure:")
        print("   1. Milvus is running (docker ps)")
        print("   2. Host and port in config.py are correct")
        print(f"   3. Current config: {Config.MILVUS_CONFIG}")
        return

    # List collections
    collections = list_all_collections(milvus)

    if collections:
        # Interactive menu
        interactive_menu(milvus)
    else:
        print("\n💡 No collections found. Run your embedding pipeline to create data.")


if __name__ == "__main__":
    # Check if tabulate is installed
    try:
        from tabulate import tabulate
    except ImportError:
        print("Installing tabulate for better table formatting...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "tabulate"])
        from tabulate import tabulate

    main()
