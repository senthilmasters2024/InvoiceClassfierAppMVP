# 🚀 Complete System Setup Guide

## What's New in This Version

### ⭐ NEW: Full Database Integration

This version includes **complete PostgreSQL and Milvus integration**:

**New Storage Modules (6 files):**
- `storage/base_storage.py` - Abstract storage interface
- `storage/database_manager.py` - PostgreSQL operations
- `storage/milvus_manager.py` - Milvus vector database
- `storage/page_manager.py` - kbd_f_pages table operations
- `storage/embedding_storage.py` - Main integration class (combines all)

**New Example Scripts (2 files):**
- `example_complete_workflow.py` - Complete end-to-end workflow
- `example_batch_processing.py` - Batch process multiple documents

---

## 📦 Complete File List

**Total: 33 files**

### Core (3 files)
- core/__init__.py
- core/base_embedder.py
- core/base_reader.py

### Embedders (5 files)
- embedders/__init__.py
- embedders/embedder_factory.py
- embedders/gemma_embedder.py
- embedders/sentence_transformer_embedder.py
- embedders/openai_embedder.py

### Readers (6 files)
- readers/__init__.py
- readers/reader_factory.py
- readers/txt_reader.py
- readers/md_reader.py
- readers/json_reader.py
- readers/pdf_reader.py

### Storage ⭐ NEW (6 files)
- storage/__init__.py
- storage/base_storage.py
- storage/database_manager.py
- storage/milvus_manager.py
- storage/page_manager.py
- storage/embedding_storage.py

### Utils (3 files)
- utils/__init__.py
- utils/config.py
- utils/text_processor.py

### Root (7 files)
- test_system.py
- example_complete_workflow.py ⭐ NEW
- example_batch_processing.py ⭐ NEW
- requirements.txt
- README.md
- QUICKSTART.md
- DOWNLOAD_GUIDE.md
- FILE_LISTING.md
- SETUP_GUIDE.md (this file)

---

## 🔧 Installation Steps

### Step 1: Extract ZIP
```bash
unzip modular_embedding_system_complete.zip -d my_embedding_project
cd my_embedding_project
```

### Step 2: Create Required Folders
```bash
mkdir -p data/train data/test models results
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

**Required packages:**
- numpy
- torch
- transformers
- psycopg2-binary
- pymilvus

### Step 4: Configure Database

Edit `utils/config.py`:

```python
POSTGRES_CONFIG = {
    'host': 'postgres-server.postgres.database.azure.com',
    'database': 'kiebidz_quadance_v2',
    'user': 'kiebidz_developer',
    'password': 'kiebidz_developer',  # Change to your password
    'port': 5432
}

MILVUS_CONFIG = {
    'host': 'localhost',  # Your Milvus server
    'port': '19530'
}
```

### Step 5: Verify Database Tables

Make sure these tables exist in PostgreSQL:
- `kbd_f_pages`
- `input_formats`
- `embedding_models`
- `page_embeddings_768`
- `page_embeddings_384`
- `page_embeddings_1536`
- `page_vector_catalog`

### Step 6: Start Milvus (If Local)

```bash
# If using Docker
cd ~/milvus
docker-compose up -d

# Verify it's running
docker-compose ps
```

---

## ✅ Testing the System

### Test 1: Basic System Test
```bash
python test_system.py
```

This tests readers, text processing, and embedders (no database required).

### Test 2: Complete Workflow (With Database)
```bash
python example_complete_workflow.py
```

This tests:
1. Reading documents
2. Generating embeddings
3. Storing in PostgreSQL
4. Storing in Milvus
5. Searching for similar documents

### Test 3: Batch Processing
```bash
# Put your documents in data/train/
python example_batch_processing.py
```

---

## 📖 Usage Examples

### Example 1: Store Single Embedding

```python
from pathlib import Path
from readers.reader_factory import ReaderFactory
from storage.embedding_storage import EmbeddingStorageManager

# Initialize
reader = ReaderFactory()
storage = EmbeddingStorageManager()

# Connect
storage.connect()

# Read document
text = reader.read_file(Path("invoice.txt"))

# Store embedding (assumes page_id=1 exists in kbd_f_pages)
result = storage.store_embedding(
    page_id=1,
    text_content=text,
    model_name="google/embeddinggemma-300m",
    input_format_name="TXT",
    format_extension=".txt"
)

print(f"Stored! Milvus ID: {result['milvus_id']}")

# Disconnect
storage.disconnect()
```

### Example 2: Search Similar Documents

```python
from storage.embedding_storage import EmbeddingStorageManager

# Initialize and connect
storage = EmbeddingStorageManager()
storage.connect()

# Search
results = storage.search_similar_pages(
    query_text="Deutsche Telekom Rechnung",
    model_name="google/embeddinggemma-300m",
    top_k=5
)

# Display results
for result in results:
    print(f"Score: {result['similarity_score']:.4f}")
    print(f"Page: {result['filename']}")
    print()

storage.disconnect()
```

### Example 3: Batch Process Folder

```python
from pathlib import Path
from readers.reader_factory import ReaderFactory
from storage.embedding_storage import EmbeddingStorageManager
from storage.page_manager import PageManager

# Setup
reader = ReaderFactory()
storage = EmbeddingStorageManager()
storage.connect()

page_manager = PageManager(storage.db)

# Process all files in folder
folder = Path("data/train")
for file_path in folder.glob("*.txt"):
    # Find page in database
    page = page_manager.get_page_by_filename(file_path.name)
    
    if page:
        # Read and store
        text = reader.read_file(file_path)
        result = storage.store_embedding(
            page_id=page['id'],
            text_content=text,
            model_name="google/embeddinggemma-300m",
            input_format_name="TXT",
            format_extension=".txt"
        )
        print(f"✅ {file_path.name}: Milvus ID {result['milvus_id']}")

storage.disconnect()
```

---

## 🔍 Database Schema Overview

### How Tables Are Connected:

```
kbd_f_pages (your documents)
    ↓
page_embeddings_768 (embeddings for 768D models)
    ↓
Milvus Collection: embeddings_768 (vector search)
    ↓
page_vector_catalog (master index of all embeddings)
```

### Key Tables:

**kbd_f_pages:**
- Contains your document pages
- Primary key: `id`
- Important fields: `filename`, `page_unique_id`, `page_nr`

**input_formats:**
- Tracks how text was extracted
- Examples: TXT, MD, JSON_ABC, JSON_DEF

**embedding_models:**
- Tracks which models were used
- Examples: google/embeddinggemma-300m

**page_embeddings_768:**
- Stores 768-dimensional embeddings
- Links to: page_id, input_format_id, embedding_model_id, milvus_id

**page_vector_catalog:**
- Master index of ALL embeddings
- Tracks which table and Milvus collection contains each embedding

---

## 🎯 Workflow: Document to Search

**Step 1: Document Page Exists**
```sql
INSERT INTO kbd_f_pages (filename, page_unique_id, ...)
VALUES ('10000_2023_0001_txt1.txt', 'A017681_...', ...)
RETURNING id;  -- page_id
```

**Step 2: Read Document**
```python
text = reader.read_file("10000_2023_0001_txt1.txt")
```

**Step 3: Store Embedding**
```python
result = storage.store_embedding(
    page_id=page_id,
    text_content=text,
    model_name="google/embeddinggemma-300m"
)
# Creates records in:
# - page_embeddings_768
# - Milvus embeddings_768 collection
# - page_vector_catalog
```

**Step 4: Search**
```python
results = storage.search_similar_pages(
    query_text="search term",
    top_k=5
)
# Searches Milvus, enriches with PostgreSQL data
```

---

## 🐛 Troubleshooting

### Issue: "Could not connect to PostgreSQL"
- Check credentials in `utils/config.py`
- Verify server is accessible
- Test: `psql -h your-server -U your-user -d your-database`

### Issue: "Could not connect to Milvus"
- Check if Milvus is running: `docker-compose ps`
- Check host/port in `utils/config.py`
- Start Milvus: `docker-compose up -d`

### Issue: "Table page_embeddings_768 does not exist"
- Run the SQL schema creation scripts
- Tables must exist before storing embeddings

### Issue: "No page found with filename"
- Page must exist in `kbd_f_pages` first
- Check filename matches exactly
- Query: `SELECT * FROM kbd_f_pages WHERE filename = 'your_file.txt'`

### Issue: "Model loading is slow"
- First run downloads the model (~500MB)
- Subsequent runs load from cache
- Cache location: `~/.cache/huggingface/`

---

## 📊 System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    YOUR APPLICATION                      │
└─────────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│              EmbeddingStorageManager                     │
│  (Coordinates PostgreSQL + Milvus + Embedders)          │
└─────────────────────────────────────────────────────────┘
         │                   │                   │
         ▼                   ▼                   ▼
┌──────────────┐  ┌───────────────┐  ┌──────────────────┐
│ Database     │  │ Milvus        │  │ Embedders        │
│ Manager      │  │ Manager       │  │ Factory          │
│              │  │               │  │                  │
│ PostgreSQL   │  │ Vector        │  │ Google Gemma     │
│ Operations   │  │ Search        │  │ Transformers     │
└──────────────┘  └───────────────┘  └──────────────────┘
         │                   │                   │
         ▼                   ▼                   ▼
┌──────────────┐  ┌───────────────┐  ┌──────────────────┐
│ PostgreSQL   │  │ Milvus        │  │ HuggingFace      │
│ Database     │  │ Collections   │  │ Models           │
└──────────────┘  └───────────────┘  └──────────────────┘
```

---

## ✨ Key Features

✅ **Modular Architecture** - Each component is separate and reusable
✅ **Multiple File Formats** - TXT, MD, JSON, PDF
✅ **Multiple Embedders** - Gemma, Sentence Transformers, OpenAI
✅ **Database Integration** - PostgreSQL + Milvus
✅ **Context Managers** - Automatic connection management
✅ **Error Handling** - Comprehensive error messages
✅ **Batch Processing** - Process folders of documents
✅ **Similarity Search** - Find similar documents
✅ **Extensible** - Easy to add new readers/embedders/storage

---

## 🎉 You're Ready!

Your complete modular embedding system with full database integration is ready to process your "alles bellege" documents!

Next steps:
1. ✅ Configure database in `utils/config.py`
2. ✅ Run `python test_system.py`
3. ✅ Run `python example_complete_workflow.py`
4. ✅ Process your documents with `python example_batch_processing.py`

Happy coding! 🚀
