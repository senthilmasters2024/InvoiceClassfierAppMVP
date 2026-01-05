# Weighted KNN Classification with Probability Distributions

Complete guide for multi-class classification using weighted K-Nearest Neighbors with full probability distributions.

## Overview

This implementation extends the binary First/Following classification to support:

- **Multi-class classification** using page_nr (0-99)
- **Weighted voting** (distance, rank, uniform, gaussian)
- **Full probability distributions** for all classes
- **K-nearest neighbors tracking** for explainability
- **Configurable distance metrics** (cosine, euclidean, manhattan)

---

## Page Number Classification Scheme

Using existing `kbd_f_pages.page_nr` field:

| page_nr | Label | Category | Description |
|---------|-------|----------|-------------|
| 0 | cover | Cover Letter | Cover letter or cover page |
| 1 | first | First Page | First page of invoice/document |
| 2-97 | following | Following Pages | Pages 2-97 of document |
| 98 | trash | Trash | Irrelevant or trash page |
| 99 | bank_receipt | Bank Receipt | Bank receipt or payment confirmation |

---

## Quick Start

### 1. Create Embeddings (if not already done)

```bash
# Create embeddings for all training documents
cd D:\InvoiceClassfierAppMVP\app\InvoiceEmbeddingMultiModel
python create_embeddings.py --all
```

### 2. Run Page Number Classification

```bash
# Using default model (gemma) with distance weighting
python run_page_nr_classification.py

# Using specific model
python run_page_nr_classification.py --model minilm

# Run all models
python run_page_nr_classification.py --all

# Custom parameters
python run_page_nr_classification.py --k 5 --weights rank --distance euclidean

# Compare weighting functions
python run_page_nr_classification.py --model gemma --weights uniform
python run_page_nr_classification.py --model gemma --weights distance
python run_page_nr_classification.py --model gemma --weights rank
python run_page_nr_classification.py --model gemma --weights gaussian
```

### 3. View Results with Probability Distributions

```bash
# View latest experiment
python utils/view_probabilities.py

# View specific experiment
python utils/view_probabilities.py --experiment-id 5

# Show only errors
python utils/view_probabilities.py --errors

# Show low confidence predictions (< 75%)
python utils/view_probabilities.py --low-confidence

# Show detailed view of specific prediction
python utils/view_probabilities.py --details 0

# Combine filters
python utils/view_probabilities.py --errors --low-confidence --limit 10
```

---

## Weight Functions Explained

### 1. **uniform** (Equal Voting)
All K neighbors have equal weight.

```
Weight = 1.0 for all neighbors
Use case: When you trust all neighbors equally
```

### 2. **distance** (Inverse Distance Weighting) **[DEFAULT]**
Closer neighbors have higher weight.

```
Weight = 1 / (distance + epsilon)
Use case: Closer embeddings should have more influence
```

### 3. **rank** (Rank-based Weighting)
Weight by inverse rank (1st neighbor = 1.0, 2nd = 0.5, 3rd = 0.33, etc.)

```
Weight = 1 / rank
Use case: Emphasize closest neighbor, diminish far neighbors
```

### 4. **gaussian** (Gaussian Kernel)
Gaussian kernel weighting based on distance distribution.

```
Weight = exp(-distance² / (2 * σ²))
Use case: Smooth decay of influence with distance
```

---

## Distance Metrics

### cosine **[DEFAULT]**
- Best for high-dimensional embeddings
- Measures angle between vectors
- Range: 0 (identical) to 2 (opposite)

### euclidean
- Straight-line distance
- Sensitive to magnitude

### manhattan
- Sum of absolute differences
- More robust to outliers

---

## Database Schema Changes

### Extended `ff_experiments` Table

New columns added:
```sql
weight_function VARCHAR(50)    -- uniform, distance, rank, gaussian
distance_metric VARCHAR(50)    -- cosine, euclidean, manhattan
n_classes INTEGER              -- Number of classes
weighted_f1_score DECIMAL(6,4) -- Weighted F1 score
macro_f1_score DECIMAL(6,4)    -- Macro F1 score
class_distribution JSONB       -- Distribution of classes
```

### Extended `ff_predictions` Table

New columns added:
```sql
class_probabilities JSONB        -- Full probability distribution
prediction_confidence DECIMAL    -- Confidence (max probability)
k_neighbors_used INTEGER         -- Number of neighbors
neighbor_page_ids JSONB          -- IDs of neighbors
neighbor_distances JSONB         -- Distances to neighbors
neighbor_labels JSONB            -- Labels of neighbors
neighbor_weights JSONB           -- Weights of neighbors
```

---

## Example Outputs

### Experiment Summary

```
==================================================================
PAGE_NR CLASSIFICATION: GEMMA
Model: google/embeddinggemma-300m
Dimension: 768
Weight function: distance
==================================================================

📋 Loading page_nr ground truth...
   ✅ Loaded 14513 pages with page_nr
   📊 Distribution:
      cover          :    45 (  0.3%)
      first          :  9480 ( 65.3%)
      following      :  4988 ( 34.4%)

🤖 Training Weighted KNN Classifier...
   K neighbors: 3
   Weight function: distance
   Distance metric: cosine
   📊 Train set: 11610 samples
   📊 Test set: 2903 samples
   ✅ Model trained!

📊 Cross-validation:
   Mean accuracy: 0.9872 (+/- 0.0043)

📊 Test Set Results:
   Accuracy: 0.9884
   Weighted F1: 0.9883
   Macro F1: 0.9201

   Confusion Matrix:
   Labels: cover, first, following
   [[   8    0    1]
    [   1 1894    1]
    [   4   28  966]]
```

### Probability Distribution Example

```
PREDICTION DETAILS
==================================================================

📄 File: 10000_2023_0001_txt1.txt
   Actual: first
   Predicted: first
   Correct: ✓ Yes
   Confidence: 98.45%
   Split: test

📊 Probability Distribution:
   first        98.45% ████████████████████
   following     1.35% ▌
   cover         0.20%

🔍 K-Nearest Neighbors (k=3):
   1. Label: first        Distance: 0.0234  Weight: 42.7350
   2. Label: first        Distance: 0.0456  Weight: 21.9298
   3. Label: first        Distance: 0.0589  Weight: 16.9779
```

### Low Confidence Example

```
⚠️  Low confidence predictions (45, confidence < 0.75):
   10000_2023_0067_txt1.txt: actual=following, predicted=first
      Probabilities: first=0.523, following=0.432, cover=0.045
   10000_2023_0089_txt1.txt: actual=first, predicted=following
      Probabilities: following=0.612, first=0.378, cover=0.010
```

---

## API Usage

### Using the Classifier Directly

```python
from classifiers.weighted_knn_classifier import WeightedKNNClassifier
import numpy as np

# Create classifier
model = WeightedKNNClassifier(
    k=5,
    weights='distance',
    distance_metric='cosine'
)

# Train
X_train = np.array([[...], [...], ...])  # Embeddings
y_train = np.array(['first', 'following', 'first', ...])  # Labels

model.fit(X_train, y_train, metadata={
    'page_ids': [1, 2, 3, ...],
    'filenames': ['doc1.txt', 'doc2.txt', ...]
})

# Predict with probabilities
X_test = np.array([[...], [...]])
probabilities = model.predict_proba(X_test)
# Returns: [[0.75, 0.20, 0.05], [0.10, 0.85, 0.05]]

# Predict with full details
details = model.predict_with_details(X_test)
# Returns list of dicts with probabilities, neighbors, etc.

for pred in details:
    print(f"Predicted: {pred['predicted_label']}")
    print(f"Confidence: {pred['confidence']:.2%}")
    print(f"Probabilities: {pred['probabilities']}")
    print(f"Neighbors: {pred['neighbors']}")
```

---

## Querying Results from Database

### Get Experiments

```sql
-- Latest experiments
SELECT
    id,
    experiment_name,
    model_key,
    test_accuracy,
    weighted_f1_score,
    weight_function,
    n_classes
FROM ff_experiments
ORDER BY created_at DESC
LIMIT 10;

-- Best performing by model
SELECT
    model_key,
    weight_function,
    MAX(test_accuracy) as best_accuracy,
    MAX(weighted_f1_score) as best_f1
FROM ff_experiments
GROUP BY model_key, weight_function
ORDER BY best_accuracy DESC;
```

### Get Predictions with Probabilities

```sql
-- All predictions for an experiment
SELECT
    filename,
    actual_label,
    predicted_label,
    prediction_confidence,
    class_probabilities,
    neighbor_labels
FROM ff_predictions
WHERE experiment_id = 1
ORDER BY prediction_confidence ASC
LIMIT 20;

-- Low confidence predictions
SELECT
    filename,
    actual_label,
    predicted_label,
    prediction_confidence,
    class_probabilities
FROM ff_predictions
WHERE experiment_id = 1
  AND prediction_confidence < 0.75
ORDER BY prediction_confidence ASC;

-- Misclassifications
SELECT
    filename,
    actual_label,
    predicted_label,
    prediction_confidence,
    class_probabilities,
    neighbor_labels,
    neighbor_distances
FROM ff_predictions
WHERE experiment_id = 1
  AND is_correct = false;
```

### Analyze Probability Distributions

```sql
-- Average confidence by actual label
SELECT
    actual_label,
    AVG(prediction_confidence) as avg_confidence,
    COUNT(*) as count,
    SUM(CASE WHEN is_correct THEN 1 ELSE 0 END)::FLOAT / COUNT(*) as accuracy
FROM ff_predictions
WHERE experiment_id = 1
GROUP BY actual_label;

-- Extract specific class probabilities from JSONB
SELECT
    filename,
    actual_label,
    class_probabilities->>'first' as prob_first,
    class_probabilities->>'following' as prob_following,
    class_probabilities->>'cover' as prob_cover
FROM ff_predictions
WHERE experiment_id = 1
LIMIT 10;
```

---

## Performance Tips

### 1. **Choose K Based on Data Size**
```
- Small datasets (< 100): k = 3-5
- Medium datasets (100-1000): k = 5-10
- Large datasets (> 1000): k = 10-20
```

### 2. **Weight Function Selection**
```
- Balanced datasets: distance or uniform
- Imbalanced datasets: distance or gaussian
- Noisy data: rank (emphasizes closest)
```

### 3. **Distance Metric**
```
- High-dimensional embeddings: cosine (recommended)
- Low-dimensional features: euclidean
- Robustness to outliers: manhattan
```

### 4. **Monitoring Confidence**
```
- High confidence (> 0.9): Strong predictions
- Medium confidence (0.7-0.9): Acceptable
- Low confidence (< 0.7): Consider manual review
```

---

## Future Extensions

### 1. Document Type Classification

Use `kbd_f_pages.document_type_id` with `kbd_d_document_types`:

```python
# Load ground truth
query = """
SELECT p.filename, dt.type_name
FROM kbd_f_pages p
JOIN kbd_d_document_types dt ON p.document_type_id = dt.id
"""
```

### 2. Vendor Classification

Use `kbd_f_pages.vendor_id` with `kbd_d_vendors`:

```python
# Load ground truth
query = """
SELECT p.filename, v.vendor_name
FROM kbd_f_pages p
JOIN kbd_d_vendors v ON p.vendor_id = v.id
"""
```

### 3. Multi-label Classification

Classify multiple attributes simultaneously:

```python
# Predict page_nr AND document_type AND vendor
# Each with its own probability distribution
```

---

## Troubleshooting

### No Embeddings Found

```bash
# Check if embeddings exist
python -c "
from storage.embedding_storage import EmbeddingStorageManager
storage = EmbeddingStorageManager()
storage.connect()
# Check Milvus collections
print(storage.milvus.get_collection('embeddings_768'))
storage.disconnect()
"

# If missing, create them
python create_embeddings.py --all
```

### Low Accuracy

1. **Check class imbalance**: Use weighted metrics
2. **Increase K**: Try larger K (5, 7, 10)
3. **Try different weights**: Test all weight functions
4. **Check data quality**: View low-confidence predictions
5. **Use more training data**: Create more embeddings

### Database Errors

```bash
# Run migration again if columns missing
python -c "
from storage.database_manager import DatabaseManager
db = DatabaseManager()
db.connect()
# Check if columns exist
query = 'SELECT column_name FROM information_schema.columns WHERE table_name = \\'ff_predictions\\' AND column_name = \\'class_probabilities\\''
print(db.execute_query(query))
db.disconnect()
"
```

---

## Summary

✅ **Implemented:**
- Weighted KNN classifier with 4 weight functions
- Full probability distributions for all classes
- K-nearest neighbors tracking for explainability
- Page number classification (0=cover, 1=first, 2-97=following, 98=trash, 99=bank receipt)
- Extended database schema (no new tables, only columns)
- Visualization and analysis tools

✅ **Ready for:**
- Multi-class classification beyond binary
- Document type classification (127 types)
- Vendor classification (1789 vendors)
- Confidence-based filtering and manual review
- Model comparison across weight functions and distance metrics

---

## Files Created

```
app/InvoiceEmbeddingMultiModel/
├── classifiers/
│   └── weighted_knn_classifier.py          # Core classifier
├── migrations/
│   └── 001_add_probability_support.sql     # Database schema updates
├── run_page_nr_classification.py           # Main classification script
├── utils/
│   └── view_probabilities.py               # Probability visualization tool
└── WEIGHTED_KNN_GUIDE.md                   # This guide
```

---

For questions or issues, consult the inline documentation in each script or check the database views:
- `v_low_confidence_predictions`: Predictions with confidence < 75%
