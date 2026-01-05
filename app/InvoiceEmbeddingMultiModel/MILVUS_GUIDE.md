# Milvus Vector Database Guide

## Current Status
✅ **Milvus is running and connected** at `localhost:19530`
⚠️ **No collections found** - You need to populate it with embeddings

## How to View Your Milvus Database

### Quick View
```bash
python view_milvus.py
```

This script provides:
1. Connection status check
2. List all collections
3. View collection details and schema
4. View statistics (vectors by format, page, etc.)
5. Test vector search functionality

### Manual Commands (Python)

```python
from storage.milvus_manager import MilvusManager

# Connect to Milvus
with MilvusManager() as milvus:
    # List all collections
    collections = milvus.list_collections()
    print(f"Collections: {collections}")

    # Get collection stats
    for coll_name in collections:
        stats = milvus.get_collection_stats(coll_name)
        print(f"{coll_name}: {stats}")

    # Search for similar vectors
    import numpy as np
    query_vector = np.random.randn(768).astype('float32')  # 768D vector
    results = milvus.search_vectors(
        collection_name="your_collection",
        query_vector=query_vector,
        top_k=5
    )
```

## How to Populate Milvus with Data

### Option 1: Using Batch Processing Example
```bash
python example_batch_processing.py
```

### Option 2: Using Complete Workflow
```bash
python example_complete_workflow.py
```

### Option 3: Custom Script

```python
from embedders.embedder_factory import EmbedderFactory
from storage.milvus_manager import MilvusManager
from readers.reader_factory import ReaderFactory
from pathlib import Path

# 1. Initialize
embedder = EmbedderFactory.create("google/embeddinggemma-300m")
reader = ReaderFactory()

# 2. Connect to Milvus
with MilvusManager() as milvus:
    # Create collection (768D for embeddinggemma)
    collection = milvus.create_collection(
        collection_name="invoice_embeddings",
        dimension=768,
        description="Invoice document embeddings"
    )

    # Create index for fast search
    milvus.create_index("invoice_embeddings")

    # 3. Process documents and insert
    doc_path = Path("data/train/document.txt")
    text = reader.read_file(doc_path)
    embedding = embedder.embed_text(text, task_type="retrieval_document")

    # Insert into Milvus
    milvus.insert_vectors(
        collection_name="invoice_embeddings",
        embeddings=[embedding],
        page_ids=[1],
        input_format_ids=[1],  # 1=txt, 2=md, 3=json
        embedding_model_ids=[1]
    )

    print("✅ Data inserted successfully!")
```

## Milvus Configuration

Located in `utils/config.py`:

```python
MILVUS_CONFIG = {
    'host': 'localhost',
    'port': '19530'
}
```

To change the connection settings:
```python
from utils.config import Config

Config.update_milvus_config(host='your-host', port='your-port')
```

## Collection Schema

Collections in this project use the following schema:

| Field | Type | Description |
|-------|------|-------------|
| id | INT64 | Auto-generated primary key |
| embedding | FLOAT_VECTOR | The embedding vector (768D for embeddinggemma) |
| page_id | INT64 | Page identifier from your database |
| input_format_id | INT64 | 1=txt, 2=md, 3=json(abc), 4=json(def) |
| embedding_model_id | INT64 | Which model generated this embedding |

## Common Operations

### Check if Milvus is Running
```bash
docker ps | findstr milvus
```

### Start Milvus (if not running)
```bash
# Using Docker
docker run -d --name milvus-standalone -p 19530:19530 -p 9091:9091 milvusdb/milvus:latest

# Or using Docker Compose (recommended)
# See: https://milvus.io/docs/install_standalone-docker.md
```

### Stop Milvus
```bash
docker stop milvus-standalone
```

### View Milvus Logs
```bash
docker logs milvus-standalone
```

## Comparing Milvus vs PostgreSQL pgvector

You have **both** options available:

### Milvus
- **Pros:** Optimized for large-scale vector search, better performance at scale
- **Cons:** Separate service to manage, additional complexity
- **Use for:** Production deployments with millions of vectors

### PostgreSQL pgvector (from vector_db_schema.sql)
- **Pros:** Single database, simpler architecture, SQL queries
- **Cons:** Slower at very large scale compared to specialized vector DB
- **Use for:** Development, smaller datasets, when SQL integration is important

## Next Steps

1. **Populate Milvus:** Run one of the example scripts to add embeddings
2. **Test Search:** Use `view_milvus.py` to explore and test vector search
3. **Integrate:** Connect your classification pipeline to use Milvus for k-NN search

## Troubleshooting

### Cannot Connect to Milvus
```bash
# Check if Milvus is running
docker ps

# Check logs
docker logs milvus-standalone

# Restart Milvus
docker restart milvus-standalone
```

### Collection Not Found
Make sure you've created the collection first:
```python
milvus.create_collection("your_collection_name", dimension=768)
```

### Search Returns No Results
1. Ensure collection has data: `collection.num_entities > 0`
2. Load collection to memory: `collection.load()`
3. Create index for better performance: `milvus.create_index(collection_name)`
