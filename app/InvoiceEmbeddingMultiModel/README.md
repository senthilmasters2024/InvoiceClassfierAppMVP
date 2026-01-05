# Modular Document Embedding System

A highly modular, extensible system for document classification using multiple embedding models and file formats, with full PostgreSQL and Milvus integration.

## 📁 Project Structure

```
project/
├── core/                          # Base classes
│   ├── __init__.py
│   ├── base_embedder.py          # Abstract embedder interface
│   └── base_reader.py            # Abstract reader interface
│
├── embedders/                     # Embedding models
│   ├── __init__.py
│   ├── gemma_embedder.py         # Google EmbeddingGemma
│   ├── sentence_transformer_embedder.py
│   ├── openai_embedder.py
│   └── embedder_factory.py       # Factory pattern
│
├── readers/                       # Document readers
│   ├── __init__.py
│   ├── txt_reader.py             # Plain text
│   ├── md_reader.py              # Markdown
│   ├── json_reader.py            # JSON (4 strategies)
│   ├── pdf_reader.py             # PDF (3 libraries)
│   └── reader_factory.py         # Factory pattern
│
├── storage/                       # Database & Vector Storage ⭐ NEW
│   ├── __init__.py
│   ├── base_storage.py           # Abstract storage interface
│   ├── database_manager.py       # PostgreSQL operations
│   ├── milvus_manager.py         # Milvus vector operations
│   ├── page_manager.py           # kbd_f_pages operations
│   └── embedding_storage.py      # Main integration class
│
├── utils/                         # Utilities
│   ├── __init__.py
│   ├── config.py                 # Configuration
│   └── text_processor.py         # Text utilities
│
├── data/                          # Data directories
│   ├── train/                    # Training documents
│   └── test/                     # Test documents
│
├── models/                        # Saved models
├── results/                       # Results & visualizations
│
├── test_system.py                # Test script
├── example_complete_workflow.py  # Complete workflow example ⭐ NEW
└── example_batch_processing.py   # Batch processing example ⭐ NEW
```

## 🚀 Features

### Supported File Formats
- **TXT**: Plain text files
- **MD**: Markdown (with optional formatting removal)
- **JSON**: Multiple extraction strategies
  - `auto`: Auto-detect best strategy
  - `flatten`: Flatten all values
  - `structured`: Preserve hierarchy
  - `invoice_fields`: Extract invoice-specific fields
- **PDF**: Support for PyPDF2, pdfplumber, or PyMuPDF

### Supported Embedding Models
- **Google EmbeddingGemma** (768D) - Currently active
- **Sentence Transformers** (384D) - Ready to enable
- **OpenAI Embeddings** (1536D/3072D) - Ready to enable

### Database Integration ⭐ NEW
- **PostgreSQL**: Full integration with your schema
  - `kbd_f_pages` - Document pages
  - `input_formats` - Text extraction methods
  - `embedding_models` - Model registry
  - `page_embeddings_*` - Dimension-specific embedding storage
  - `page_vector_catalog` - Master embedding index
- **Milvus**: Vector similarity search
  - Auto-create collections by dimension
  - Efficient similarity search
  - Integration with PostgreSQL metadata

### Modular Architecture
Each component is in its own file with clear responsibilities:
- **Readers**: Extract text from different formats
- **Embedders**: Generate vector embeddings
- **Factories**: Create appropriate instances
- **Utilities**: Text processing and configuration

## 📦 Installation

### Required Packages
```bash
# Core dependencies
pip install numpy torch transformers psycopg2-binary pymilvus

# Optional: For additional PDF support
pip install PyPDF2 pdfplumber pymupdf

# Optional: For Sentence Transformers
pip install sentence-transformers

# Optional: For OpenAI embeddings
pip install openai
```

## 🔧 Configuration

Edit `utils/config.py` to set your database and paths:

```python
# PostgreSQL Configuration
POSTGRES_CONFIG = {
    'host': 'your-postgres-server.com',
    'database': 'your_database',
    'user': 'your_user',
    'password': 'your_password',
    'port': 5432
}

# Milvus Configuration
MILVUS_CONFIG = {
    'host': 'localhost',
    'port': '19530'
}
```

## 📖 Usage Examples

### 1. Read Documents

```python
from readers.reader_factory import ReaderFactory

# Initialize reader factory
reader_factory = ReaderFactory(
    json_strategy='invoice_fields',  # For invoice JSONs
    md_strip_formatting=True          # Remove markdown formatting
)

# Read any supported file
text = reader_factory.read_file(Path("document.pdf"))
print(f"Extracted {len(text)} characters")
```

### 2. Generate Embeddings

```python
from embedders.embedder_factory import EmbedderFactory

# Create embedder
embedder = EmbedderFactory.create("google/embeddinggemma-300m")

# Generate embedding
text = "Rechnung Deutsche Telekom AG"
embedding = embedder.embed_text(text, task_type="retrieval_document")

print(f"Generated {len(embedding)}-dimensional vector")
```

### 3. Complete Pipeline

```python
from pathlib import Path
from readers.reader_factory import ReaderFactory
from embedders.embedder_factory import EmbedderFactory
from utils.text_processor import TextProcessor

# Read document
reader = ReaderFactory()
text = reader.read_file(Path("invoice.json"))

# Process text (use first 40%, max 2000 chars)
processed = TextProcessor.extract_percentage(text, 0.4)
processed = TextProcessor.truncate_text(processed, 2000)

# Generate embedding
embedder = EmbedderFactory.create("google/embeddinggemma-300m")
embedding = embedder.embed_text(processed)

print(f"Pipeline complete: {len(embedding)}D embedding")
```

## 🧪 Testing

Run the test script to verify everything works:

```bash
python test_system.py
```

This will test:
- Document readers for all formats
- Text processing utilities
- Embedding generation
- Complete pipeline

## 📊 Database Schema

The system integrates with PostgreSQL and Milvus:

### Key Tables

1. **kbd_f_pages**: Store document pages
2. **input_formats**: Track text extraction methods
3. **embedding_models**: Track embedding models
4. **page_embeddings_768**: Store 768D embeddings (Gemma)
5. **page_embeddings_384**: Store 384D embeddings (MiniLM)
6. **page_embeddings_1536**: Store 1536D embeddings (OpenAI)
7. **page_vector_catalog**: Master index of all embeddings

### Relationships

```
kbd_f_pages (1) ──→ (N) page_embeddings_768
                  ──→ (N) page_embeddings_384
                  ──→ (N) page_embeddings_1536

input_formats (1) ──→ (N) page_embeddings_*
embedding_models (1) ──→ (N) page_embeddings_*

page_embeddings_* ──→ Milvus (via milvus_id)
```

## 🔌 Extending the System

### Add New Document Reader

1. Create `readers/your_reader.py`:
```python
from core.base_reader import BaseDocumentReader

class YourReader(BaseDocumentReader):
    def can_read(self, file_path):
        return file_path.suffix == '.your_ext'
    
    def read(self, file_path):
        # Your implementation
        pass
    
    def get_supported_extensions(self):
        return ['.your_ext']
```

2. Add to `readers/reader_factory.py`:
```python
from readers.your_reader import YourReader

self.readers = [
    # ... existing readers
    YourReader()
]
```

### Add New Embedding Model

1. Create `embedders/your_embedder.py`:
```python
from core.base_embedder import BaseEmbedder

class YourEmbedder(BaseEmbedder):
    def load_model(self):
        # Load your model
        pass
    
    def embed_text(self, text, task_type=None):
        # Generate embedding
        pass
```

2. Add to `embedders/embedder_factory.py`:
```python
EMBEDDER_REGISTRY = {
    # ... existing embedders
    'your_model': YourEmbedder
}
```

## 🎯 Use Cases

### Invoice Classification (First/Following Pages)
```python
# Classify invoice pages
from readers.reader_factory import ReaderFactory
from embedders.embedder_factory import EmbedderFactory

reader = ReaderFactory(json_strategy='invoice_fields')
embedder = EmbedderFactory.create("google/embeddinggemma-300m")

# Process invoice
text = reader.read_file(Path("invoice.json"))
embedding = embedder.embed_text(text, task_type="classification")

# Use embedding for KNN classification
# ... (classification logic)
```

### Document Search
```python
# Generate query embedding
query = "Deutsche Telekom Rechnung"
query_embedding = embedder.embed_text(query, task_type="retrieval_query")

# Search in Milvus
# ... (search logic)
```

### Batch Processing
```python
from pathlib import Path

# Process all documents in folder
for file_path in Path("data/train").glob("*"):
    text = reader.read_file(file_path)
    if text:
        embedding = embedder.embed_text(text)
        # Store embedding
```

## 📝 Notes

- **Google EmbeddingGemma**: 768 dimensions, best for German invoices
- **JSON Strategy**: Use `invoice_fields` for structured invoice data
- **Text Length**: Recommended max 2000 characters per embedding
- **Performance**: Gemma runs on CPU, use GPU for faster processing

## 🐛 Troubleshooting

**Problem**: PDF reading fails
- **Solution**: Install PDF library: `pip install PyPDF2`

**Problem**: Model loading is slow
- **Solution**: Models are cached after first load

**Problem**: "No reader available" error
- **Solution**: Check file extension is in supported list

**Problem**: Database connection fails
- **Solution**: Verify PostgreSQL credentials in config.py

## 📚 References

- [EmbeddingGemma Documentation](https://huggingface.co/google/embeddinggemma-300m)
- [Milvus Documentation](https://milvus.io/docs)
- [PostgreSQL psycopg2](https://www.psycopg.org/)

## 🤝 Contributing

To add new features:
1. Create new module in appropriate package
2. Extend base class from `core/`
3. Register in factory
4. Add tests
5. Update documentation

## 📄 License

[Your License Here]
