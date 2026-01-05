# Quick Start Guide

## Setup (5 minutes)

### 1. Install Dependencies
```bash
# Core packages only (minimal install)
pip install numpy torch transformers psycopg2-binary pymilvus

# Or install everything
pip install -r requirements.txt
```

### 2. Configure Database
Edit `utils/config.py`:
```python
POSTGRES_CONFIG = {
    'host': 'your-server.postgres.database.azure.com',
    'database': 'kiebidz_quadance_v2',
    'user': 'your_user',
    'password': 'your_password',
    'port': 5432
}

MILVUS_CONFIG = {
    'host': 'localhost',  # Your Milvus server
    'port': '19530'
}
```

### 3. Create Test File
Create `test_document.txt` with sample content:
```
Rechnung Nr. 2024-001
Deutsche Telekom AG
Friedrich-Ebert-Allee 140
53113 Bonn

Rechnungsdatum: 24.12.2024
Gesamtbetrag: 199,99 EUR
```

### 4. Run Test
```bash
python test_system.py
```

## Your First Embedding (2 minutes)

```python
from pathlib import Path
from readers.reader_factory import ReaderFactory
from embedders.embedder_factory import EmbedderFactory

# 1. Read document
reader = ReaderFactory()
text = reader.read_file(Path("test_document.txt"))

# 2. Generate embedding
embedder = EmbedderFactory.create("google/embeddinggemma-300m")
embedding = embedder.embed_text(text)

print(f"Success! Generated {len(embedding)}-dimensional embedding")
print(f"First 5 values: {embedding[:5]}")
```

## Process Your Invoice Stack

### Step 1: Organize Files
```
data/
├── train/
│   ├── 10000_2023_0001_txt1.txt
│   ├── 10000_2023_0002_txt1.txt
│   └── ...
└── test/
    ├── 20000_2024_0001_txt1.txt
    └── ...
```

### Step 2: Read All Files
```python
from pathlib import Path
from readers.reader_factory import ReaderFactory

reader = ReaderFactory(json_strategy='invoice_fields')

# Process all training files
train_dir = Path("data/train")
for file_path in train_dir.glob("*.txt"):
    text = reader.read_file(file_path)
    print(f"Read: {file_path.name} ({len(text)} chars)")
```

### Step 3: Generate Embeddings
```python
from embedders.embedder_factory import EmbedderFactory

embedder = EmbedderFactory.create("google/embeddinggemma-300m")

for file_path in train_dir.glob("*.txt"):
    text = reader.read_file(file_path)
    if text:
        embedding = embedder.embed_text(text, task_type="classification")
        # Store embedding in database
        # ... (your storage logic)
```

## Different File Formats

### JSON Files
```python
# For structured invoice JSON
reader = ReaderFactory(json_strategy='invoice_fields')
text = reader.read_file(Path("invoice.json"))
```

### Markdown Files
```python
# Remove formatting
reader = ReaderFactory(md_strip_formatting=True)
text = reader.read_file(Path("document.md"))
```

### PDF Files
```python
# Auto-detect best PDF library
reader = ReaderFactory()
text = reader.read_file(Path("invoice.pdf"))
```

## Using Different Embedding Models

### Google EmbeddingGemma (768D)
```python
embedder = EmbedderFactory.create("google/embeddinggemma-300m")
embedding = embedder.embed_text(text)  # 768 dimensions
```

### Sentence Transformers (384D)
```python
# First: pip install sentence-transformers
embedder = EmbedderFactory.create("sentence-transformers/all-MiniLM-L6-v2")
embedding = embedder.embed_text(text)  # 384 dimensions
```

### OpenAI (1536D)
```python
# First: pip install openai
# Set OPENAI_API_KEY environment variable
embedder = EmbedderFactory.create("text-embedding-3-small", api_key="your-key")
embedding = embedder.embed_text(text)  # 1536 dimensions
```

## Text Processing Options

### Use Only First 40% of Document
```python
from utils.text_processor import TextProcessor

# Good for headers/top portion classification
text = reader.read_file(file_path)
text_40 = TextProcessor.extract_percentage(text, 0.4)
embedding = embedder.embed_text(text_40)
```

### Limit Text Length
```python
# Max 2000 characters
text = TextProcessor.truncate_text(text, max_chars=2000)
embedding = embedder.embed_text(text)
```

### Get Text Statistics
```python
stats = TextProcessor.get_text_stats(text)
print(f"Characters: {stats['total_characters']}")
print(f"Words: {stats['word_count']}")
print(f"Lines: {stats['line_count']}")
```

## Common Patterns

### Pattern 1: Batch Processing
```python
from pathlib import Path

files = list(Path("data/train").glob("*.txt"))
total = len(files)

for idx, file_path in enumerate(files, 1):
    print(f"Processing {idx}/{total}: {file_path.name}")
    text = reader.read_file(file_path)
    embedding = embedder.embed_text(text)
    # Store in database
```

### Pattern 2: Multiple Formats Per Document
```python
# Same document, different formats
formats = ['txt', 'json', 'md']
page_id = 123

for fmt in formats:
    file_path = Path(f"document.{fmt}")
    text = reader.read_file(file_path)
    embedding = embedder.embed_text(text)
    # Store with different input_format_id
```

### Pattern 3: Comparison Across Models
```python
models = [
    "google/embeddinggemma-300m",
    "sentence-transformers/all-MiniLM-L6-v2"
]

for model_name in models:
    embedder = EmbedderFactory.create(model_name)
    embedding = embedder.embed_text(text)
    print(f"{model_name}: {len(embedding)} dimensions")
```

## Troubleshooting

### Problem: Import errors
```python
# Make sure you're in the project directory
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
```

### Problem: Model downloads slowly
```python
# Models are cached after first download
# Location: ~/.cache/huggingface/
```

### Problem: Out of memory
```python
# Process in smaller batches
# Or use CPU instead of GPU for Gemma
embedder = EmbedderFactory.create(
    "google/embeddinggemma-300m",
    device='cpu'
)
```

## Next Steps

1. ✅ Read your documents
2. ✅ Generate embeddings
3. 📊 Store in PostgreSQL + Milvus
4. 🔍 Implement similarity search
5. 🤖 Train classification model
6. 🎯 Deploy system

See `README.md` for full documentation!
