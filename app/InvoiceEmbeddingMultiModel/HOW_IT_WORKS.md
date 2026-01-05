# How The Multi-Model Embedding System Works

## Overview

This system automatically handles all the database tables and Milvus collections for you. You just run one command!

## Database Architecture (Already Implemented)

### PostgreSQL Tables

1. **input_formats** - Tracks input file formats (TXT, MD, JSON, etc.)
2. **embedding_models** - Tracks embedding models (gemma, minilm, mpnet, etc.)
3. **page_embeddings_768** - Stores 768-dimensional embeddings
4. **page_embeddings_384** - Stores 384-dimensional embeddings
5. **page_vector_catalog** - Links everything together (page → format → model → embedding)
6. **kbd_f_pages** - Your existing pages table (linked via page_id)

### Milvus Collections

- **embeddings_768** - Vector storage for 768D embeddings
- **embeddings_384** - Vector storage for 384D embeddings

## How create_embeddings.py Works

When you run `python create_embeddings.py`, here's what happens automatically:

### Step 1: File Processing
```
TrainDocument/10000_2023_0001_txt1.txt
    ↓
Reads file content
    ↓
Matches with kbd_f_pages table
```

### Step 2: Metadata Management
```python
# Automatically creates/gets input format
input_format_id = get_or_create_input_format('TXT', '.txt')
# Result: id = 1 in input_formats table

# Automatically creates/gets embedding model
embedding_model_id = get_or_create_embedding_model(
    'google/embeddinggemma-300m',
    'Google',
    768
)
# Result: id = 1 in embedding_models table
```

### Step 3: Embedding Generation
```python
# Uses selected model to create embedding
embedding_vector = model.embed_text(text)
# Result: [768-dimensional vector]
```

### Step 4: Storage (Parallel)

#### PostgreSQL Storage
```sql
-- Stores in dimension-specific table
INSERT INTO page_embeddings_768 (
    page_id,
    input_format_id,
    embedding_model_id,
    milvus_id
) VALUES (123, 1, 1, 456789);

-- Creates catalog entry linking everything
INSERT INTO page_vector_catalog (
    page_id,
    input_format_id,
    embedding_model_id,
    embedding_table,
    embedding_record_id,
    milvus_collection,
    milvus_id
) VALUES (
    123,             -- page_id
    1,               -- input_format_id (TXT)
    1,               -- embedding_model_id (gemma)
    'page_embeddings_768',
    99,              -- record_id in page_embeddings_768
    'embeddings_768',
    456789           -- milvus vector id
);
```

#### Milvus Storage
```python
# Stores vector in Milvus
milvus.insert_vectors(
    collection_name='embeddings_768',
    embeddings=[embedding_vector],
    page_ids=[123],
    input_format_ids=[1],
    embedding_model_ids=[1]
)
# Result: milvus_id = 456789
```

## Usage Examples

### Interactive Mode (Recommended First Time)
```bash
python create_embeddings.py
```
You'll see a menu to select models.

### Use All Models (Compare Performance)
```bash
python create_embeddings.py --all
```
Trains with gemma, minilm, and mpnet.

### Use Specific Model
```bash
python create_embeddings.py --model gemma
```

### List Available Models
```bash
python create_embeddings.py --list
```

## What Gets Created

### Example: Training 100 files with 2 models (gemma + minilm)

**PostgreSQL:**
- `input_formats`: 1 record (TXT)
- `embedding_models`: 2 records (gemma, minilm)
- `page_embeddings_768`: 100 records (gemma embeddings)
- `page_embeddings_384`: 100 records (minilm embeddings)
- `page_vector_catalog`: 200 records (100 × 2 models)

**Milvus:**
- `embeddings_768`: 100 vectors
- `embeddings_384`: 100 vectors

## Data Flow Diagram

```
TrainDocument/*.txt
        ↓
    [Read File]
        ↓
    [Match with kbd_f_pages]
        ↓
    [Select Model: gemma/minilm/mpnet]
        ↓
    [Generate Embedding]
        ↓
    ┌───────────────┴───────────────┐
    ↓                               ↓
[PostgreSQL]                    [Milvus]
    ↓                               ↓
input_formats              embeddings_768
embedding_models           embeddings_384
page_embeddings_768
page_embeddings_384
page_vector_catalog
```

## Querying Your Data

### Get all embeddings for a page
```python
from storage.embedding_storage import EmbeddingStorageManager

with EmbeddingStorageManager() as storage:
    embeddings = storage.get_page_embeddings(page_id=123)
    # Returns list with all models used for this page
```

### Search similar pages
```python
from storage.embedding_storage import EmbeddingStorageManager

with EmbeddingStorageManager() as storage:
    results = storage.search_similar_pages(
        query_text="Invoice from Deutsche Telekom",
        model_name="google/embeddinggemma-300m",
        top_k=5
    )
    # Returns 5 most similar pages
```

### View in Milvus
```bash
python view_milvus.py
```

## Multi-Model Comparison

The system supports multiple models so you can:

1. **Compare accuracy** - Which model performs best for your documents?
2. **Compare speed** - MiniLM is faster, MPNet is more accurate
3. **Compare dimensions** - 384D vs 768D impact on performance
4. **A/B testing** - Run same classifier with different embedding models

## Next Steps

After creating embeddings:

1. **View data**: `python view_milvus.py`
2. **Run classifier**: `python first_following_classifier.py`
3. **Compare results**: Check `page_vector_catalog` table to see which model works best
4. **Test different models**: Re-run with `--all` to compare

## Troubleshooting

### "No matching page in kbd_f_pages"
Your txt filename doesn't match any record in kbd_f_pages table. Check:
- Filename format
- page_unique_id pattern in database

### "Table page_embeddings_768 does not exist"
Run the SQL schema creation script first to create all tables.

### "Milvus connection failed"
Make sure Milvus is running:
```bash
docker ps | findstr milvus
```

## System Benefits

✅ **Automatic table management** - No manual SQL needed
✅ **Multi-model support** - Compare different embedding models
✅ **Dimension flexibility** - Supports 384D, 768D, 1536D, 3072D
✅ **Linked data** - PostgreSQL ↔ Milvus automatically synced
✅ **Metadata tracking** - Knows which model created which embedding
✅ **Efficient storage** - Dimension-specific tables for optimal queries
✅ **One command** - `python create_embeddings.py` does everything
