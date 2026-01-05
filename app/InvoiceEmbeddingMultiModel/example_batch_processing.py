"""
Example: Batch Processing - Process Multiple Documents from Folder
"""
from pathlib import Path
from readers.reader_factory import ReaderFactory
from storage.embedding_storage import EmbeddingStorageManager
from storage.page_manager import PageManager
from utils.text_processor import TextProcessor


def process_folder(
    folder_path: Path,
    storage_manager: EmbeddingStorageManager,
    model_name: str = "google/embeddinggemma-300m"
):
    """
    Process all documents in a folder
    
    Args:
        folder_path: Path to folder containing documents
        storage_manager: EmbeddingStorageManager instance
        model_name: Embedding model to use
    """
    reader = ReaderFactory(json_strategy='invoice_fields')
    page_manager = PageManager(storage_manager.db)
    
    # Get all supported files
    supported_extensions = reader.get_supported_extensions()
    files = []
    for ext in supported_extensions:
        files.extend(folder_path.glob(f"*{ext}"))
    
    print(f"📂 Found {len(files)} files in {folder_path}")
    
    processed = 0
    failed = 0
    skipped = 0
    
    for idx, file_path in enumerate(files, 1):
        print(f"\n[{idx}/{len(files)}] Processing: {file_path.name}")
        
        try:
            # Read file
            text = reader.read_file(file_path)
            if not text:
                print(f"  ⚠️  Could not read file, skipping")
                skipped += 1
                continue
            
            # Process text
            processed_text = TextProcessor.truncate_text(text, max_chars=2000)
            
            # Find corresponding page in database by filename
            page = page_manager.get_page_by_filename(file_path.name)
            
            if not page:
                print(f"  ⚠️  No page found in kbd_f_pages with filename: {file_path.name}")
                print(f"  💡 Creating placeholder (in production, page should exist)")
                # In production, the page should already exist in kbd_f_pages
                # Here we skip it
                skipped += 1
                continue
            
            page_id = page['id']
            
            # Determine input format
            format_name = file_path.suffix.upper().replace('.', '')
            
            # Store embedding
            result = storage_manager.store_embedding(
                page_id=page_id,
                text_content=processed_text,
                model_name=model_name,
                input_format_name=format_name,
                format_extension=file_path.suffix,
                task_type="classification"
            )
            
            print(f"  ✅ Success!")
            print(f"     Page ID: {result['page_id']}")
            print(f"     Dimension: {result['embedding_dimension']}")
            print(f"     Milvus ID: {result['milvus_id']}")
            
            processed += 1
            
        except Exception as e:
            print(f"  ❌ Failed: {e}")
            failed += 1
    
    return processed, failed, skipped


def main():
    """Batch processing example"""
    
    print("="*70)
    print("BATCH PROCESSING: Process Documents from Folder")
    print("="*70)
    
    # Initialize storage manager
    print("\n1️⃣  Initializing storage manager...")
    storage_manager = EmbeddingStorageManager()
    
    # Connect to databases
    print("\n2️⃣  Connecting to databases...")
    storage_manager.connect()
    
    try:
        # Process train folder
        train_folder = Path("data/train")
        
        if not train_folder.exists():
            print(f"\n⚠️  Folder not found: {train_folder}")
            print("   Creating folder and adding sample file...")
            train_folder.mkdir(parents=True, exist_ok=True)
            
            # Create sample file
            sample_file = train_folder / "sample_invoice.txt"
            with open(sample_file, 'w', encoding='utf-8') as f:
                f.write("""Rechnung Nr. 2024-001
Deutsche Telekom AG
Gesamtbetrag: 199,99 EUR
""")
            print(f"   Created: {sample_file}")
        
        print(f"\n3️⃣  Processing documents in {train_folder}...")
        
        processed, failed, skipped = process_folder(
            train_folder,
            storage_manager,
            model_name="google/embeddinggemma-300m"
        )
        
        # Summary
        print("\n" + "="*70)
        print("BATCH PROCESSING SUMMARY")
        print("="*70)
        print(f"✅ Processed: {processed}")
        print(f"❌ Failed: {failed}")
        print(f"⚠️  Skipped: {skipped}")
        print(f"📊 Total: {processed + failed + skipped}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        # Disconnect
        print("\n4️⃣  Disconnecting from databases...")
        storage_manager.disconnect()


if __name__ == "__main__":
    main()
