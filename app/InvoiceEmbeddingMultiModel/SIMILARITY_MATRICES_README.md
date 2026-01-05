# Cosine Similarity Matrices - Implementation Guide

## Overview

The system now supports automatic calculation and storage of cosine similarity matrices in two separate tables:

### 1. **embedding_percentage_similarity**
Compares different text percentages for the **same page**
- **Purpose**: Determine if partial text (e.g., 40%) is sufficient for classification
- **Example**: How similar is the embedding of 100% text vs 40% text for invoice X?

### 2. **embedding_page_similarity**
Compares **different pages** with each other
- **Purpose**: Find duplicate/similar documents, cluster invoices
- **Example**: How similar is invoice A to invoice B?

---

## Setup Instructions

### Step 1: Create Similarity Tables
Run this script **ONCE** to create the database tables:

```bash
python setup_similarity_tables.py
```

This creates:
- `embedding_percentage_similarity` table
- `embedding_page_similarity` table
- All necessary indexes

### Step 2: Create Embeddings with Multiple Percentages
Run the training script with multiple text percentages:

```bash
# Single model, two percentages (100% and 40%)
python create_embeddings.py --model gemma --percentages 1.0,0.4

# All models, two percentages
python create_embeddings.py --all --percentages 1.0,0.4

# Custom percentages (100%, 60%, 40%)
python create_embeddings.py --model gemma --percentages 1.0,0.6,0.4
```

**What happens:**
1. Creates embeddings for each file with each percentage
2. Stores embeddings in PostgreSQL and Milvus
3. **Automatically calculates and stores similarities**

---

## How It Works

### During Training with `--percentages 1.0,0.4`:

For 115 files with gemma model:

**Phase 1: Create Embeddings**
- Creates 230 embeddings (115 × 2 percentages)
- Stores in `page_embeddings_768` and Milvus

**Phase 2: Calculate Percentage Similarities**
- Compares 100% vs 40% for each of 115 pages
- Stores 115 similarity scores in `embedding_percentage_similarity`

**Phase 3: Calculate Page Similarities**
- For 100% text: Compares all 115 pages = 6,555 pairs (115 × 114 / 2)
- For 40% text: Compares all 115 pages = 6,555 pairs
- Stores 13,110 similarity scores in `embedding_page_similarity`

**Total**: 13,225 similarity scores calculated

---

## Database Schema

### embedding_percentage_similarity
```sql
CREATE TABLE embedding_percentage_similarity (
    id SERIAL PRIMARY KEY,
    page_id INTEGER NOT NULL,
    page_unique_id VARCHAR(255),
    embedding_model_id INTEGER NOT NULL,
    input_format_id INTEGER NOT NULL,
    percentage_1 DECIMAL(3,2) NOT NULL,      -- e.g., 1.00
    percentage_2 DECIMAL(3,2) NOT NULL,      -- e.g., 0.40
    cosine_similarity FLOAT NOT NULL,        -- 0.0 to 1.0
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**Query Examples:**
```sql
-- Find pages where 40% text is very similar to 100% text (>0.95)
SELECT page_id, page_unique_id, cosine_similarity
FROM embedding_percentage_similarity
WHERE embedding_model_id = 1
AND percentage_1 = 1.0
AND percentage_2 = 0.4
AND cosine_similarity > 0.95
ORDER BY cosine_similarity DESC;

-- Average similarity across all pages
SELECT AVG(cosine_similarity) as avg_similarity
FROM embedding_percentage_similarity
WHERE percentage_1 = 1.0 AND percentage_2 = 0.4;
```

### embedding_page_similarity
```sql
CREATE TABLE embedding_page_similarity (
    id SERIAL PRIMARY KEY,
    page_id_1 INTEGER NOT NULL,
    page_id_2 INTEGER NOT NULL,
    page_unique_id_1 VARCHAR(255),
    page_unique_id_2 VARCHAR(255),
    embedding_model_id INTEGER NOT NULL,
    input_format_id INTEGER NOT NULL,
    text_percentage DECIMAL(3,2) NOT NULL,   -- Which percentage was used
    cosine_similarity FLOAT NOT NULL,        -- 0.0 to 1.0
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT page_order_check CHECK (page_id_1 < page_id_2)
);
```

**Query Examples:**
```sql
-- Find most similar pages to page 123
SELECT
    CASE
        WHEN page_id_1 = 123 THEN page_id_2
        ELSE page_id_1
    END as similar_page_id,
    CASE
        WHEN page_id_1 = 123 THEN page_unique_id_2
        ELSE page_unique_id_1
    END as similar_page_unique_id,
    cosine_similarity
FROM embedding_page_similarity
WHERE (page_id_1 = 123 OR page_id_2 = 123)
AND text_percentage = 1.0
ORDER BY cosine_similarity DESC
LIMIT 10;

-- Find potential duplicate invoices (similarity > 0.99)
SELECT
    p1.filename as file1,
    p2.filename as file2,
    eps.cosine_similarity
FROM embedding_page_similarity eps
JOIN kbd_f_pages p1 ON eps.page_id_1 = p1.id
JOIN kbd_f_pages p2 ON eps.page_id_2 = p2.id
WHERE eps.cosine_similarity > 0.99
AND eps.text_percentage = 1.0
ORDER BY eps.cosine_similarity DESC;

-- Compare similarity distributions (100% vs 40% text)
SELECT
    text_percentage,
    COUNT(*) as num_comparisons,
    AVG(cosine_similarity) as avg_similarity,
    MIN(cosine_similarity) as min_similarity,
    MAX(cosine_similarity) as max_similarity
FROM embedding_page_similarity
WHERE embedding_model_id = 1
GROUP BY text_percentage;
```

---

## Use Cases

### 1. Optimize Text Percentage
Determine the minimum text percentage needed for accurate classification:

```sql
-- How similar are 40% embeddings to 100% embeddings?
SELECT
    AVG(cosine_similarity) as avg,
    STDDEV(cosine_similarity) as stddev,
    MIN(cosine_similarity) as min,
    MAX(cosine_similarity) as max
FROM embedding_percentage_similarity
WHERE percentage_1 = 1.0 AND percentage_2 = 0.4;
```

**If avg > 0.95**: 40% text is likely sufficient
**If avg < 0.85**: Need more text for reliable classification

### 2. Find Duplicate Invoices
```sql
SELECT
    p1.page_unique_id,
    p2.page_unique_id,
    eps.cosine_similarity
FROM embedding_page_similarity eps
JOIN kbd_f_pages p1 ON eps.page_id_1 = p1.id
JOIN kbd_f_pages p2 ON eps.page_id_2 = p2.id
WHERE eps.cosine_similarity > 0.98
ORDER BY eps.cosine_similarity DESC;
```

### 3. Cluster Similar Documents
```sql
-- Find all invoices similar to a specific vendor
WITH target_pages AS (
    SELECT id FROM kbd_f_pages
    WHERE page_unique_id LIKE '%A017681%'
)
SELECT
    p.page_unique_id,
    AVG(eps.cosine_similarity) as avg_similarity_to_vendor
FROM embedding_page_similarity eps
JOIN kbd_f_pages p ON (eps.page_id_1 = p.id OR eps.page_id_2 = p.id)
WHERE (eps.page_id_1 IN (SELECT id FROM target_pages)
    OR eps.page_id_2 IN (SELECT id FROM target_pages))
AND p.id NOT IN (SELECT id FROM target_pages)
GROUP BY p.page_unique_id
HAVING AVG(eps.cosine_similarity) > 0.9
ORDER BY avg_similarity_to_vendor DESC;
```

### 4. Compare Model Performance
Which model creates more distinct clusters?

```sql
SELECT
    em.model_name,
    AVG(eps.cosine_similarity) as avg_similarity,
    STDDEV(eps.cosine_similarity) as similarity_spread
FROM embedding_page_similarity eps
JOIN embedding_models em ON eps.embedding_model_id = em.id
WHERE eps.text_percentage = 1.0
GROUP BY em.model_name
ORDER BY similarity_spread DESC;
```

**Higher spread** = Better at distinguishing documents

---

## Performance Notes

### Calculation Costs
For N pages and P percentages:

**Percentage similarities**: N comparisons (cheap)
**Page similarities**: N × (N-1) / 2 × P comparisons (expensive)

Example for 115 pages, 2 percentages:
- Percentage similarities: 115 comparisons (~1 second)
- Page similarities: 13,110 comparisons (~30 seconds)

### Optimization
The system caches vectors in memory during page-to-page comparison to avoid repeated Milvus queries.

---

## Files Modified/Created

### New Files
1. `setup_similarity_tables.py` - Creates similarity tables
2. `utils/similarity_calculator.py` - Cosine similarity functions
3. `SIMILARITY_MATRICES_README.md` - This documentation

### Modified Files
1. `storage/embedding_storage.py` - Added similarity calculation methods
2. `storage/milvus_manager.py` - Added `get_vector_by_metadata()` method
3. `create_embeddings.py` - Added similarity calculation after embedding creation

---

## Complete Workflow Example

```bash
# 1. Setup (once)
python setup_similarity_tables.py

# 2. Create embeddings with similarities
python create_embeddings.py --model gemma --percentages 1.0,0.4

# 3. Query results
psql -U invoice_user -d InvoiceClassifier
```

```sql
-- Check percentage similarities
SELECT * FROM embedding_percentage_similarity LIMIT 10;

-- Check page similarities
SELECT * FROM embedding_page_similarity LIMIT 10;

-- Find optimal text percentage
SELECT
    percentage_2,
    AVG(cosine_similarity) as avg_similarity
FROM embedding_percentage_similarity
WHERE percentage_1 = 1.0
GROUP BY percentage_2
ORDER BY percentage_2;
```

---

## Troubleshooting

### No similarities calculated
- Check that you used `--percentages` with at least 2 values
- Verify similarity tables exist: `\dt *similarity*` in psql

### Similarity calculation takes too long
- Normal for large datasets (115 pages = 13K comparisons)
- Consider reducing page count for testing
- Page similarities are O(N²)

### Missing vectors in Milvus
- Run cleanup script and re-train:
  ```bash
  python cleanup_all_embeddings.py
  python create_embeddings.py --model gemma --percentages 1.0,0.4
  ```
