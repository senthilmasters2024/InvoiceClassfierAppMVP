# 📦 DOWNLOAD & SETUP GUIDE

## Complete File Structure

Download all files below and organize them in this **EXACT** structure:

```
my_embedding_project/          # Your project root folder
│
├── core/                       # Core base classes
│   ├── __init__.py            ✅ Download
│   ├── base_embedder.py       ✅ Download
│   └── base_reader.py         ✅ Download
│
├── embedders/                  # Embedding models
│   ├── __init__.py            ✅ Download
│   ├── embedder_factory.py    ✅ Download
│   ├── gemma_embedder.py      ✅ Download
│   ├── sentence_transformer_embedder.py  ✅ Download
│   └── openai_embedder.py     ✅ Download
│
├── readers/                    # Document readers
│   ├── __init__.py            ✅ Download
│   ├── reader_factory.py      ✅ Download
│   ├── txt_reader.py          ✅ Download
│   ├── md_reader.py           ✅ Download
│   ├── json_reader.py         ✅ Download
│   └── pdf_reader.py          ✅ Download
│
├── utils/                      # Utilities
│   ├── __init__.py            ✅ Download
│   ├── config.py              ✅ Download
│   └── text_processor.py      ✅ Download
│
├── data/                       # Create empty folders
│   ├── train/                 📁 (empty - for your training docs)
│   └── test/                  📁 (empty - for your test docs)
│
├── models/                     📁 (empty - saved models go here)
├── results/                    📁 (empty - results go here)
│
├── test_system.py             ✅ Download
├── requirements.txt           ✅ Download
├── README.md                  ✅ Download
└── QUICKSTART.md              ✅ Download
```

---

## 📋 Download Checklist

### Phase 1: Core Modules (3 files)
- [ ] `core/__init__.py`
- [ ] `core/base_embedder.py`
- [ ] `core/base_reader.py`

### Phase 2: Embedders (5 files)
- [ ] `embedders/__init__.py`
- [ ] `embedders/embedder_factory.py`
- [ ] `embedders/gemma_embedder.py`
- [ ] `embedders/sentence_transformer_embedder.py`
- [ ] `embedders/openai_embedder.py`

### Phase 3: Readers (6 files)
- [ ] `readers/__init__.py`
- [ ] `readers/reader_factory.py`
- [ ] `readers/txt_reader.py`
- [ ] `readers/md_reader.py`
- [ ] `readers/json_reader.py`
- [ ] `readers/pdf_reader.py`

### Phase 4: Utils (3 files)
- [ ] `utils/__init__.py`
- [ ] `utils/config.py`
- [ ] `utils/text_processor.py`

### Phase 5: Root Files (4 files)
- [ ] `test_system.py`
- [ ] `requirements.txt`
- [ ] `README.md`
- [ ] `QUICKSTART.md`

**Total: 21 files**

---

## 🚀 Setup Instructions

### Step 1: Create Project Structure
```bash
# Windows (PowerShell)
New-Item -ItemType Directory -Path my_embedding_project
cd my_embedding_project
New-Item -ItemType Directory -Path core, embedders, readers, utils, data, data/train, data/test, models, results

# Linux/Mac
mkdir -p my_embedding_project/{core,embedders,readers,utils,data/{train,test},models,results}
cd my_embedding_project
```

### Step 2: Download Files
Download all 21 files from the file browser and place them in their respective folders according to the structure above.

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Configure Database
Edit `utils/config.py`:
```python
POSTGRES_CONFIG = {
    'host': 'your-postgres-server.postgres.database.azure.com',
    'database': 'kiebidz_quadance_v2',
    'user': 'your_user',
    'password': 'your_password',
    'port': 5432
}

MILVUS_CONFIG = {
    'host': 'localhost',
    'port': '19530'
}
```

### Step 5: Create Test File
Create `test_document.txt` in the project root:
```text
Rechnung Nr. 2024-001
Deutsche Telekom AG
Gesamtbetrag: 199,99 EUR
```

### Step 6: Run Test
```bash
python test_system.py
```

---

## 📂 File Details

### Core Files (Foundation)
| File | Size | Purpose |
|------|------|---------|
| `core/__init__.py` | ~200 B | Package exports |
| `core/base_embedder.py` | ~1.5 KB | Abstract embedder interface |
| `core/base_reader.py` | ~1 KB | Abstract reader interface |

### Embedder Files (AI Models)
| File | Size | Purpose |
|------|------|---------|
| `embedders/__init__.py` | ~300 B | Package exports |
| `embedders/embedder_factory.py` | ~2 KB | Create embedders |
| `embedders/gemma_embedder.py` | ~3 KB | Google EmbeddingGemma (active) |
| `embedders/sentence_transformer_embedder.py` | ~2 KB | Sentence Transformers |
| `embedders/openai_embedder.py` | ~2.5 KB | OpenAI embeddings |

### Reader Files (File Processors)
| File | Size | Purpose |
|------|------|---------|
| `readers/__init__.py` | ~300 B | Package exports |
| `readers/reader_factory.py` | ~2 KB | Create readers |
| `readers/txt_reader.py` | ~1.5 KB | Read .txt files |
| `readers/md_reader.py` | ~3 KB | Read .md files |
| `readers/json_reader.py` | ~6 KB | Read .json files (4 strategies) |
| `readers/pdf_reader.py` | ~4 KB | Read .pdf files (3 libraries) |

### Utility Files (Helpers)
| File | Size | Purpose |
|------|------|---------|
| `utils/__init__.py` | ~200 B | Package exports |
| `utils/config.py` | ~2 KB | Configuration |
| `utils/text_processor.py` | ~3 KB | Text processing utilities |

### Root Files (Documentation & Testing)
| File | Size | Purpose |
|------|------|---------|
| `test_system.py` | ~5 KB | Test script |
| `requirements.txt` | ~500 B | Dependencies |
| `README.md` | ~15 KB | Full documentation |
| `QUICKSTART.md` | ~8 KB | Quick start guide |

---

## ✅ Verification

After downloading, verify your structure:

```bash
# Check file count
# Windows (PowerShell)
(Get-ChildItem -Recurse -File).Count  # Should be 21

# Linux/Mac
find . -type f | wc -l  # Should be 21

# List all Python files
# Windows (PowerShell)
Get-ChildItem -Recurse -Filter "*.py" | Select-Object Name

# Linux/Mac
find . -name "*.py" -type f
```

**Expected Python files (17 total):**
```
core/__init__.py
core/base_embedder.py
core/base_reader.py
embedders/__init__.py
embedders/embedder_factory.py
embedders/gemma_embedder.py
embedders/sentence_transformer_embedder.py
embedders/openai_embedder.py
readers/__init__.py
readers/reader_factory.py
readers/txt_reader.py
readers/md_reader.py
readers/json_reader.py
readers/pdf_reader.py
utils/__init__.py
utils/config.py
utils/text_processor.py
test_system.py
```

---

## 🎯 Quick Start After Download

```bash
# 1. Navigate to project
cd my_embedding_project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create test file (copy sample above)
# Save as test_document.txt

# 4. Run test
python test_system.py
```

---

## 🐛 Common Issues

**Issue: "No module named 'core'"**
- Solution: Make sure you're in the project root directory
- Check: All `__init__.py` files are present

**Issue: Import errors**
- Solution: Verify folder structure matches exactly
- Check: Each folder has its `__init__.py`

**Issue: "FileNotFoundError"**
- Solution: Create empty folders: data/train, data/test, models, results
- Check: Folder structure is correct

---

## 📝 Notes

- All `__init__.py` files are **different** - each one exports its package's modules
- Don't rename folders or files - the imports depend on exact names
- Create empty folders (data, models, results) - they're needed for the system
- Edit `utils/config.py` with your database credentials before running

---

## 🎉 You're Ready!

Once all 21 files are downloaded and in the correct structure, you can:
1. Process your invoice documents (.txt, .md, .json, .pdf)
2. Generate embeddings with Google EmbeddingGemma
3. Store in PostgreSQL + Milvus
4. Build your classification system

Happy coding! 🚀
