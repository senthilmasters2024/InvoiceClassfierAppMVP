"""
Test Script - Modular Embedding System
Test the complete system with your documents
"""
import sys
from pathlib import Path

# Add all module paths
sys.path.insert(0, str(Path(__file__).parent))

from embedders.embedder_factory import EmbedderFactory
from readers.reader_factory import ReaderFactory
from utils.config import Config
from utils.text_processor import TextProcessor


def test_readers():
    """Test document readers with different file types"""
    print("\n" + "="*60)
    print("TESTING DOCUMENT READERS")
    print("="*60)
    
    # Initialize reader factory
    reader_factory = ReaderFactory(json_strategy='auto', md_strip_formatting=True)
    
    print(f"\nSupported extensions: {reader_factory.get_supported_extensions()}")
    
    # Test with a sample file (adjust path to your file)
    test_file = Path("test_document.txt")
    
    if test_file.exists():
        print(f"\nReading: {test_file}")
        text = reader_factory.read_file(test_file)
        
        if text:
            stats = TextProcessor.get_text_stats(text)
            print(f"✅ Successfully read file")
            print(f"   Characters: {stats['total_characters']}")
            print(f"   Words: {stats['word_count']}")
            print(f"   Lines: {stats['line_count']}")
            print(f"\n   First 200 chars:")
            print(f"   {text[:200]}...")
        else:
            print("❌ Failed to read file")
    else:
        print(f"\n⚠️  Test file not found: {test_file}")
        print("   Create a test file or modify the path")


def test_embedders():
    """Test embedding models"""
    print("\n" + "="*60)
    print("TESTING EMBEDDING MODELS")
    print("="*60)
    
    # Show available models
    available = EmbedderFactory.get_available_models()
    print("\nAvailable models:")
    for category, models in available.items():
        print(f"\n  {category}:")
        for model in models:
            print(f"    - {model}")
    
    # Test Google EmbeddingGemma
    print("\n" + "-"*60)
    print("Testing Google EmbeddingGemma...")
    print("-"*60)
    
    try:
        embedder = EmbedderFactory.create("google/embeddinggemma-300m")
        embedder.load_model()
        
        test_text = "This is a test invoice from Deutsche Telekom AG"
        embedding = embedder.embed_text(test_text, task_type="retrieval_document")
        
        if embedding is not None:
            print(f"✅ Successfully generated embedding")
            print(f"   Dimension: {len(embedding)}")
            print(f"   First 5 values: {embedding[:5]}")
        else:
            print("❌ Failed to generate embedding")
            
    except Exception as e:
        print(f"❌ Error: {e}")


def test_complete_pipeline():
    """Test complete pipeline: Read → Process → Embed"""
    print("\n" + "="*60)
    print("TESTING COMPLETE PIPELINE")
    print("="*60)
    
    # Configuration
    test_file = Path("test_document.txt")
    
    if not test_file.exists():
        print(f"\n⚠️  Please create a test file: {test_file}")
        return
    
    # Step 1: Read document
    print("\nStep 1: Reading document...")
    reader_factory = ReaderFactory()
    text = reader_factory.read_file(test_file)
    
    if not text:
        print("❌ Failed to read document")
        return
    
    print(f"✅ Read {len(text)} characters")
    
    # Step 2: Process text
    print("\nStep 2: Processing text...")
    # Extract first 40% of text
    processed_text = TextProcessor.extract_percentage(text, percentage=0.4)
    # Truncate to max length
    processed_text = TextProcessor.truncate_text(processed_text, max_chars=2000)
    
    print(f"✅ Processed to {len(processed_text)} characters")
    
    # Step 3: Generate embedding
    print("\nStep 3: Generating embedding...")
    try:
        embedder = EmbedderFactory.create("google/embeddinggemma-300m")
        embedding = embedder.embed_text(processed_text, task_type="retrieval_document")
        
        if embedding is not None:
            print(f"✅ Generated {len(embedding)}-dimensional embedding")
            print(f"   Sample values: {embedding[:5]}")
        else:
            print("❌ Failed to generate embedding")
    except Exception as e:
        print(f"❌ Error: {e}")


def test_text_processor():
    """Test text processing utilities"""
    print("\n" + "="*60)
    print("TESTING TEXT PROCESSOR")
    print("="*60)
    
    sample_text = """
    Rechnung Nr. 2024-001
    Deutsche Telekom AG
    
    Betrag: 199,99 EUR
    """
    
    print("\nOriginal text:")
    print(sample_text)
    
    stats = TextProcessor.get_text_stats(sample_text)
    print(f"\nText statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Test percentage extraction
    text_40 = TextProcessor.extract_percentage(sample_text, 0.4)
    print(f"\nFirst 40%:")
    print(text_40)
    
    # Test truncation
    text_50 = TextProcessor.truncate_text(sample_text, max_chars=50)
    print(f"\nTruncated to 50 chars:")
    print(text_50)


def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("MODULAR EMBEDDING SYSTEM - TEST SUITE")
    print("="*60)
    
    # Ensure directories exist
    Config.ensure_directories()
    print(f"\n📁 Base directory: {Config.BASE_DIR}")
    print(f"📁 Models directory: {Config.MODELS_DIR}")
    print(f"📁 Results directory: {Config.RESULTS_DIR}")
    
    # Run tests
    test_readers()
    test_text_processor()
    test_embedders()
    test_complete_pipeline()
    
    print("\n" + "="*60)
    print("TEST SUITE COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
