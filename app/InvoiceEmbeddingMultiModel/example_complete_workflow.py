"""
Example: Complete Workflow - Read Document → Generate Embedding → Store in DB
"""
from pathlib import Path
from readers.reader_factory import ReaderFactory
from storage.embedding_storage import EmbeddingStorageManager
from utils.text_processor import TextProcessor


def main():
    """Complete workflow example"""
    
    print("="*70)
    print("COMPLETE WORKFLOW: Document → Embedding → Database Storage")
    print("="*70)
    
    # Initialize components
    print("\n1️⃣  Initializing components...")
    reader_factory = ReaderFactory(json_strategy='invoice_fields')
    storage_manager = EmbeddingStorageManager()
    
    # Connect to databases
    print("\n2️⃣  Connecting to databases...")
    storage_manager.connect()
    
    try:
        # Example: Read a document
        print("\n3️⃣  Reading document...")
        doc_path = Path("test_document.txt")
        
        if not doc_path.exists():
            print(f"⚠️  {doc_path} not found. Creating sample...")
            with open(doc_path, 'w', encoding='utf-8') as f:
                f.write("""Rechnung Nr. 2024-001
Deutsche Telekom AG
Friedrich-Ebert-Allee 140
53113 Bonn

Rechnungsdatum: 24.12.2024
Gesamtbetrag: 199,99 EUR
""")
        
        text = reader_factory.read_file(doc_path)
        print(f"✅ Read {len(text)} characters")
        
        # Process text
        print("\n4️⃣  Processing text...")
        processed_text = TextProcessor.truncate_text(text, max_chars=2000)
        stats = TextProcessor.get_text_stats(processed_text)
        print(f"   Characters: {stats['total_characters']}")
        print(f"   Words: {stats['word_count']}")
        
        # Example: Assume we have a page_id from kbd_f_pages
        # In real usage, you would query the database to get the page_id
        print("\n5️⃣  Storing embedding in database...")
        print("   Note: Using example page_id=1")
        print("   In production, query kbd_f_pages to get real page_id")
        
        # Store embedding
        result = storage_manager.store_embedding(
            page_id=1,  # Replace with real page_id from kbd_f_pages
            text_content=processed_text,
            model_name="google/embeddinggemma-300m",
            input_format_name="TXT",
            format_extension=".txt",
            task_type="retrieval_document"
        )
        
        print(f"✅ Embedding stored successfully!")
        print(f"   Page ID: {result['page_id']}")
        print(f"   Dimension: {result['embedding_dimension']}")
        print(f"   PostgreSQL Table: {result['embedding_table']}")
        print(f"   PostgreSQL Record ID: {result['embedding_record_id']}")
        print(f"   Milvus Collection: {result['milvus_collection']}")
        print(f"   Milvus ID: {result['milvus_id']}")
        print(f"   Catalog ID: {result['catalog_id']}")
        
        # Example: Search for similar documents
        print("\n6️⃣  Searching for similar documents...")
        query = "Deutsche Telekom Rechnung"
        similar_pages = storage_manager.search_similar_pages(
            query_text=query,
            model_name="google/embeddinggemma-300m",
            top_k=3
        )
        
        print(f"✅ Found {len(similar_pages)} similar pages:")
        for idx, page in enumerate(similar_pages, 1):
            print(f"\n   Result {idx}:")
            print(f"   Similarity: {page['similarity_score']:.4f}")
            print(f"   Page ID: {page['page_id']}")
            print(f"   Filename: {page['filename']}")
            print(f"   Page Unique ID: {page['page_unique_id']}")
        
        print("\n" + "="*70)
        print("✅ WORKFLOW COMPLETED SUCCESSFULLY")
        print("="*70)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        # Disconnect
        print("\n7️⃣  Disconnecting from databases...")
        storage_manager.disconnect()


if __name__ == "__main__":
    main()
