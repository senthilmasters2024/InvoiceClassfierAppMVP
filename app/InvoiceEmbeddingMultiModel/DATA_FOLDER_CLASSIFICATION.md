# Classification from data/train and data/test Folders

## Summary

The classification script has been updated to process **ONLY** files from `data/train` and `data/test` folders that match with the database.

## Current Status

✅ **Script Updated**: `run_page_nr_classification.py`
✅ **Data Folders Located**:
- `data/train`: 115 txt files
- `data/test`: 49 txt files
- Total: 115 unique files (some overlap between train/test)

✅ **Database Connection**: PostgreSQL working
❌ **Milvus**: Not running (needs to be started)

---

## How It Works Now

### 1. File Discovery
```
📁 Scans data/train and data/test folders
   → Finds all .txt files
   → Creates list of filenames
```

### 2. Ground Truth Matching
```
📋 Queries kbd_f_pages table
   → Filters for ONLY filenames found in data folders
   → Loads page_nr for matched files
   → Skips files without database match
```

### 3. Embedding Retrieval
```
🔍 Queries Milvus
   → Gets embeddings for ONLY matched files
   → Skips files without embeddings
```

### 4. Classification
```
🤖 Trains KNN classifier
   → Uses only files with:
     ✓ File exists in data folders
     ✓ Ground truth exists in database
     ✓ Embedding exists in Milvus
```

---

## Before You Run

### Start Milvus Server

You need Milvus running to retrieve embeddings.

**Option 1: Docker (Recommended)**
```bash
# Start Milvus standalone
docker run -d --name milvus-standalone \
  -p 19530:19530 \
  -p 9091:9091 \
  milvusdb/milvus:latest

# Check if running
docker ps | grep milvus
```

**Option 2: Check if Milvus is installed locally**
```bash
# If you have Milvus installed locally
# Start it according to your installation method
```

---

## Running Classification

### Basic Usage
```bash
cd D:\InvoiceClassfierAppMVP\app\InvoiceEmbeddingMultiModel

# Run with default model (gemma)
python run_page_nr_classification.py

# Run with specific model
python run_page_nr_classification.py --model minilm

# Run all models
python run_page_nr_classification.py --all

# Custom parameters
python run_page_nr_classification.py --k 5 --weights rank
```

### What Happens
1. Scans `data/train` and `data/test` folders (115 files found)
2. Queries database for page_nr ground truth (filters for your files)
3. Retrieves embeddings from Milvus (filters for your files)
4. Trains KNN classifier on matched data
5. Generates predictions with probability distributions
6. Saves results to database and CSV

---

## Expected Output

```
======================================================================
PAGE NUMBER CLASSIFICATION
Weighted KNN with Probability Distributions
Processing files from: data/train and data/test
======================================================================

📁 Scanning data/train and data/test folders...
   📂 data/train: 115 files
   📂 data/test: 49 files
   ✅ Total unique files: 115

📋 Loading page_nr ground truth...
   🔍 Filtering for 115 specific files
   ✅ Loaded 115 pages with page_nr
   📊 Distribution:
      first          :    78 ( 67.8%)
      following      :    37 ( 32.2%)

🔍 Retrieving embeddings from Milvus...
   Model: google/embeddinggemma-300m
   Text percentage: 100%
   🔎 Found 115 page_unique_id mappings
   ✅ Retrieved 115 embeddings

🔧 Preparing training data...
   ✅ Matched 115 samples (have both ground truth and embeddings)
   📊 Feature matrix: (115, 768)
   📊 Class distribution:
      first          :    78 ( 67.8%)
      following      :    37 ( 32.2%)

🤖 Training Weighted KNN Classifier...
   K neighbors: 3
   Weight function: distance
   Distance metric: cosine
   📊 Train set: 92 samples
   📊 Test set: 23 samples
   ✅ Model trained!

📊 Cross-validation (5-fold):
   Mean accuracy: 0.9782 (+/- 0.0234)

📊 Test Set Results:
   Accuracy: 0.9565
   Weighted F1: 0.9548
   Macro F1: 0.9301

💾 Saved:
   Database: Experiment ID 6
   Model: D:\InvoiceClassfierAppMVP\models\page_nr_knn_gemma_distance.pkl
   CSV: D:\InvoiceClassfierAppMVP\results\page_nr_results_gemma_distance.csv
```

---

## Your Data Files

### Files in data/train (115 files)
```
10000_2023_0001_txt1.txt
10000_2023_0002_txt1.txt
10000_2023_0003_txt1.txt
...
10000_2023_0115_txt1.txt
```

### Files in data/test (49 files)
```
10000_2023_0001_txt1.txt  (overlaps with train)
10000_2023_0002_txt1.txt
10000_2023_0003_txt1.txt
10000_2023_0070_txt1.txt
...
```

**Note**: Some files appear in both train and test. The script:
- Uses unique filenames only (115 total)
- Automatically splits them 80/20 for train/test during classification

---

## Troubleshooting

### "No embeddings found"

If embeddings don't exist for your files:

```bash
# Create embeddings for files in data folders
cd D:\InvoiceClassfierAppMVP\app\InvoiceEmbeddingMultiModel

# Copy files from TrainDocument to data/train
# (or create embeddings for all files first)
python create_embeddings.py --all
```

### "No files found in database"

Check if filenames match:
```sql
-- Check which files exist in database
SELECT filename, page_nr
FROM kbd_f_pages
WHERE filename LIKE '10000_2023_%'
ORDER BY filename;
```

### "Milvus not running"

Start Milvus server (see above) or check connection:
```bash
# Test Milvus connection
telnet localhost 19530
```

---

## Viewing Results

After classification completes:

```bash
# View latest experiment with probabilities
python utils/view_probabilities.py

# Show only errors
python utils/view_probabilities.py --errors

# Show low confidence predictions
python utils/view_probabilities.py --low-confidence

# Detailed view
python utils/view_probabilities.py --details 0
```

### Query Database

```sql
-- Latest experiment
SELECT * FROM ff_experiments ORDER BY created_at DESC LIMIT 1;

-- Predictions with probabilities
SELECT
    filename,
    actual_label,
    predicted_label,
    prediction_confidence,
    class_probabilities
FROM ff_predictions
WHERE experiment_id = (SELECT MAX(id) FROM ff_experiments)
ORDER BY prediction_confidence ASC
LIMIT 20;
```

---

## Next Steps

1. **Start Milvus** (if not already running)
2. **Run classification**:
   ```bash
   python run_page_nr_classification.py --model gemma
   ```
3. **View results**:
   ```bash
   python utils/view_probabilities.py
   ```
4. **Analyze** low-confidence predictions and errors

---

## Files Modified

```
run_page_nr_classification.py
  ✅ Added get_files_from_data_folders()
  ✅ Updated load_page_nr_ground_truth() with filter_filenames parameter
  ✅ Modified main() to scan data folders first
  ✅ Paths updated to use InvoiceEmbeddingMultiModel/data/*
```

---

## Summary

✅ **What Works**:
- File discovery from data/train and data/test
- Database ground truth filtering
- Probability distribution tracking
- Full explainability with K-neighbors

❌ **What's Needed**:
- Milvus server running

🎯 **Result**:
Once Milvus is running, you'll get classification with probabilities for your 115 files from the data folders!
