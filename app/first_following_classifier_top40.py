"""
First/Following Classifier - Top 40% Version
This classifier uses only the first 40% of document text for embedding generation.
Focus on document headers for more efficient and often more accurate classification.
"""

import json
import pickle
import numpy as np
import sqlite3
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.io as pio

from utils.pdf_text import extract_text_from_pdf
# Reuse core functions from main classifier
from first_following_classifier import (
    get_embedder,
    load_ground_truth_labels,
    extract_document_id,
    chunk_text
)
try:
    from llm_reasoning import get_gemma_reasoner
    LLM_REASONING_AVAILABLE = True
except ImportError:
    LLM_REASONING_AVAILABLE = False
    print("⚠️  LLM reasoning module not available")

# Paths - All use "top40" prefix to keep separate from full-text classifier
BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_DOC_DIR = BASE_DIR / "app" / "TrainDocument"
GROUND_TRUTH_PATH = BASE_DIR / "app" / "groundtruth" / "ground_truth_actual_pages.json"
MODEL_PATH = BASE_DIR / "models" / "ff_top40_knn_model.pkl"
RESULT_PATH = BASE_DIR / "results" / "ff_top40_predictions.csv"
SQLITE_PATH = BASE_DIR / "results" / "embeddings_store.db"
UPLOAD_DIR = BASE_DIR / "uploads"

# Configuration
DEFAULT_K_NEIGHBORS = 3
TEXT_PERCENTAGE = 0.40  # Use only top 40% of text


# ==================== Text Processing (TOP 40% VERSION) ====================

def extract_top_40_percent(text):
    """
    Extract only the first 40% of text content.
    This focuses on document headers which are most distinctive.
    """
    if not text:
        return ""

    char_count = int(len(text) * TEXT_PERCENTAGE)
    return text[:char_count]


def read_txt_file_top40(filepath):
    """Read text file and return only top 40%"""
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()
    return extract_top_40_percent(text)


def get_avg_embedding_from_chunks_top40(text):
    """
    Generate average embedding from text chunks (top 40% only).
    """
    if not text or not text.strip():
        return [0.0] * 768

    # Extract only top 40%
    top_text = extract_top_40_percent(text)

    chunks = chunk_text(top_text, max_chars=2000)
    embeddings = []

    embedder = get_embedder()

    for chunk in chunks:
        if chunk.strip():
            emb = embedder.embed_text(chunk)
            if emb is not None:
                embeddings.append(np.array(emb))

    if len(embeddings) > 1:
        avg_embedding = np.mean(embeddings, axis=0)
        return avg_embedding.tolist()
    elif len(embeddings) == 1:
        return embeddings[0].tolist()
    else:
        return [0.0] * 768


# ==================== Database Operations (TOP 40% VERSION) ====================

def initialize_ff_top40_sqlite():
    """Create separate table for Top 40% embeddings"""
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(SQLITE_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS ff_top40_embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            document_id TEXT,
            label TEXT,
            embedding TEXT NOT NULL,
            is_training BOOLEAN NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            pca_x REAL,
            pca_y REAL,
            top_neighbors TEXT,
            top_similarities TEXT,
            llm_reasoning TEXT
        )
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_ff_top40_filename
        ON ff_top40_embeddings(filename, is_training)
    """)
    conn.commit()
    conn.close()


def insert_ff_top40_embedding_to_sqlite(filename, document_id, label, embedding, is_training):
    """Insert Top 40% embedding"""
    conn = sqlite3.connect(SQLITE_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id FROM ff_top40_embeddings
        WHERE filename = ? AND is_training = ?
    """, (filename, int(is_training)))

    if cursor.fetchone():
        conn.close()
        return

    cursor.execute("""
        INSERT INTO ff_top40_embeddings
        (filename, document_id, label, embedding, is_training)
        VALUES (?, ?, ?, ?, ?)
    """, (filename, document_id, label, json.dumps(embedding), int(is_training)))

    conn.commit()
    conn.close()


def get_ff_top40_embedding_from_cache(filename, is_training):
    """Retrieve cached Top 40% embedding"""
    conn = sqlite3.connect(SQLITE_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT embedding, label, document_id
        FROM ff_top40_embeddings
        WHERE filename = ? AND is_training = ?
    """, (filename, int(is_training)))
    row = cursor.fetchone()
    conn.close()

    if row:
        return json.loads(row[0]), row[1], row[2]
    return None, None, None


# ==================== Training Pipeline (TOP 40% VERSION) ====================

def load_training_documents_top40():
    """Load training documents (same as original, just returns paths)"""
    ground_truth = load_ground_truth_labels()
    training_data = []
    missing_files = []

    for doc_id, label in ground_truth.items():
        expected_filename = f"Alle Belege_{int(doc_id):04d}_txt1.txt"
        filepath = TRAIN_DOC_DIR / expected_filename

        if filepath.exists():
            training_data.append((filepath, doc_id, label))
        else:
            missing_files.append(doc_id)

    if missing_files:
        print(f"⚠️  Missing files: {len(missing_files)} documents")

    print(f"✅ Loaded {len(training_data)} training documents")
    label_counts = {}
    for _, _, label in training_data:
        label_counts[label] = label_counts.get(label, 0) + 1
    print(f"   Label distribution: {label_counts}")

    return training_data


def train_ff_top40_knn_model(k=DEFAULT_K_NEIGHBORS, progress_callback=None):
    """
    Train KNN model using only top 40% of document text.
    """
    print(f"\n{'='*60}")
    print("🚀 Training Top 40% First/Following Classifier")
    print(f"{'='*60}\n")

    initialize_ff_top40_sqlite()

    X, y, filenames, doc_ids = [], [], [], []
    training_docs = load_training_documents_top40()

    total_docs = len(training_docs)
    print(f"📚 Processing {total_docs} documents (using top 40% of text)...\n")

    for idx, (filepath, doc_id, label) in enumerate(tqdm(training_docs, desc="Generating embeddings")):
        if progress_callback:
            progress_callback((idx + 1) / total_docs)

        embedding = None

        # Check cache
        cached_emb, _, _ = get_ff_top40_embedding_from_cache(filepath.name, is_training=True)

        if cached_emb:
            embedding = cached_emb
        else:
            try:
                text = read_txt_file_top40(filepath)  # TOP 40% extraction here
                if not text or not text.strip():
                    print(f"⚠️  Empty file: {filepath.name}")
                    continue

                embedding = get_avg_embedding_from_chunks_top40(text)

                if embedding is None or len(embedding) == 0:
                    print(f"⚠️  Failed to generate embedding for {filepath.name}")
                    continue

                insert_ff_top40_embedding_to_sqlite(
                    filepath.name, doc_id, label, embedding, True
                )
            except Exception as e:
                print(f"❌ Error processing {filepath.name}: {e}")
                continue

        if embedding is not None and len(embedding) > 0:
            X.append(embedding)
            y.append(label)
            filenames.append(filepath.name)
            doc_ids.append(doc_id)

    print(f"\n✅ Embeddings complete: {len(X)} documents processed")

    if len(X) == 0:
        raise ValueError("❌ No embeddings were generated!")

    # Train KNN
    print(f"\n🎯 Training KNN classifier (k={k})...")
    model = KNeighborsClassifier(n_neighbors=k, metric='cosine')

    X = np.array(X)
    y = np.array(y)

    print(f"   Training data shape: X={X.shape}, y={y.shape}")
    model.fit(X, y)

    model._fit_X_filenames = filenames
    model._fit_X_doc_ids = doc_ids
    model._fit_X_embeddings = X.tolist()

    # Save model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    print(f"💾 Model saved to {MODEL_PATH}")

    # Statistics
    label_counts = pd.Series(y).value_counts()
    stats = {
        "total_documents": len(training_docs),
        "documents_processed": len(X),
        "first_count": int(label_counts.get("First", 0)),
        "following_count": int(label_counts.get("Following", 0)),
        "k_neighbors": k,
        "embedding_dimension": len(X[0]) if len(X) > 0 else 0,
        "text_percentage_used": f"{TEXT_PERCENTAGE * 100}%"
    }

    print(f"\n{'='*60}")
    print("📊 Training Statistics:")
    print(f"{'='*60}")
    for key, value in stats.items():
        print(f"   {key}: {value}")
    print(f"{'='*60}\n")

    return model, stats


# ==================== Classification Pipeline (TOP 40% VERSION) ====================

def classify_ff_top40_test_documents(model, test_dir=None, with_reasoning=False):
    """Classify test documents using top 40% model"""
    if test_dir is None:
        test_dir = UPLOAD_DIR / "test"

    print(f"\n{'='*60}")
    print("🔍 Classifying with Top 40% Model")
    print(f"{'='*60}\n")

    X_test, filenames, embeddings = [], [], []
    document_texts = {}  # Store texts for reasoning
    test_files = list(test_dir.glob("*.pdf")) + list(test_dir.glob("*.txt"))

    if not test_files:
        print("⚠️  No test files found")
        return [], pd.DataFrame()

    print(f"📄 Processing {len(test_files)} test files...\n")

    for file in tqdm(test_files, desc="Generating embeddings"):
        cached_emb, _, _ = get_ff_top40_embedding_from_cache(file.name, is_training=False)

        text = None
        if cached_emb:
            embedding = cached_emb
            # Read text if needed for reasoning
            if with_reasoning:
                try:
                    if file.suffix == '.pdf':
                        text = extract_text_from_pdf(file)
                    else:
                        with open(file, 'r', encoding='utf-8', errors='ignore') as f:
                            text = f.read()
                except Exception as e:
                    print(f"⚠️  Could not read text for {file.name}: {e}")
        else:
            try:
                if file.suffix == '.pdf':
                    text = extract_text_from_pdf(file)
                else:
                    with open(file, 'r', encoding='utf-8', errors='ignore') as f:
                        text = f.read()

                embedding = get_avg_embedding_from_chunks_top40(text)  # TOP 40%
                insert_ff_top40_embedding_to_sqlite(file.name, None, None, embedding, False)
            except Exception as e:
                print(f"❌ Error processing {file.name}: {e}")
                continue

        X_test.append(embedding)
        filenames.append(file.name)
        embeddings.append(embedding)

        # Store text for reasoning
        if text:
            document_texts[file.name] = text

    # Predict
    print(f"\n🎯 Making predictions...")
    predicted_labels = model.predict(X_test)

    results = []
    predictions_data = []

    # Load reasoner if needed
    reasoner = None
    if with_reasoning and LLM_REASONING_AVAILABLE:
        print(f"\n🧠 Loading Gemma 2B for reasoning generation...")
        try:
            reasoner = get_gemma_reasoner()
        except Exception as e:
            print(f"⚠️  Failed to load reasoner: {e}")
            with_reasoning = False

    for i, (filename, pred_label) in enumerate(zip(filenames, predicted_labels)):
        distances, indices = model.kneighbors([X_test[i]], n_neighbors=min(3, len(model._fit_X_filenames)))

        similarities = [1 - dist for dist in distances[0]]
        confidence = np.mean(similarities)

        neighbor_filenames = [model._fit_X_filenames[idx] for idx in indices[0]]
        neighbor_labels = [model.predict([model._fit_X_embeddings[idx]])[0] for idx in indices[0]]

        results.append((filename, pred_label, confidence))

        # Generate reasoning if requested
        reasoning = ""
        if with_reasoning and reasoner and filename in document_texts:
            print(f"   Generating reasoning for {filename}...")
            try:
                # Use top 40% text for reasoning (consistent with classifier)
                doc_text = document_texts[filename]
                reasoning = reasoner.generate_reasoning(
                    document_text=doc_text,
                    predicted_label=pred_label,
                    confidence=confidence,
                    top_neighbors=neighbor_filenames
                )
            except Exception as e:
                print(f"⚠️  Failed to generate reasoning for {filename}: {e}")
                reasoning = f"Error generating reasoning: {str(e)}"

        predictions_data.append({
            "Filename": filename,
            "PredictedLabel": pred_label,
            "Confidence": f"{confidence:.4f}",
            "TopNeighbors": "; ".join(neighbor_filenames),
            "TopSimilarities": "; ".join([f"{s:.4f}" for s in similarities]),
            "NeighborLabels": "; ".join(neighbor_labels),
            "LLM_Reasoning": reasoning if with_reasoning else ""
        })

    predictions_df = pd.DataFrame(predictions_data)
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(RESULT_PATH, index=False)

    print(f"\n✅ Classification complete!")
    print(f"💾 Results saved to {RESULT_PATH}")

    label_counts = predictions_df['PredictedLabel'].value_counts()
    print(f"\n{'='*60}")
    print("📊 Classification Summary:")
    print(f"{'='*60}")
    for label, count in label_counts.items():
        print(f"   {label}: {count}")
    print(f"{'='*60}\n")

    return results, predictions_df


def classify_single_document_top40(model, filepath, with_reasoning=False):
    """Classify single document with top 40% model"""
    try:
        if filepath.suffix == '.pdf':
            text = extract_text_from_pdf(filepath)
        else:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()

        embedding = get_avg_embedding_from_chunks_top40(text)  # TOP 40%
    except Exception as e:
        return {"error": str(e), "prediction": None, "confidence": 0}

    prediction = model.predict([embedding])[0]
    distances, indices = model.kneighbors([embedding], n_neighbors=min(3, len(model._fit_X_filenames)))
    neighbors = [model._fit_X_filenames[idx] for idx in indices[0]]
    similarities = [1 - d for d in distances[0]]
    confidence = np.mean(similarities)

    result = {
        "prediction": prediction,
        "confidence": confidence,
        "neighbors": neighbors,
        "similarities": similarities
    }

    # Generate reasoning if requested
    if with_reasoning and LLM_REASONING_AVAILABLE:
        try:
            reasoner = get_gemma_reasoner()
            reasoning = reasoner.generate_reasoning(
                document_text=text,
                predicted_label=prediction,
                confidence=confidence,
                top_neighbors=neighbors
            )
            result["reasoning"] = reasoning
        except Exception as e:
            result["reasoning"] = f"Error generating reasoning: {str(e)}"

    return result


# ==================== Visualization (TOP 40% VERSION) ====================

def generate_ff_top40_pca_visualization():
    """Generate PCA visualizations for Top 40% classifier"""
    print(f"\n{'='*60}")
    print("📊 Generating Top 40% PCA Visualizations")
    print(f"{'='*60}\n")

    conn = sqlite3.connect(SQLITE_PATH)
    df = pd.read_sql_query(
        "SELECT filename, label, embedding, is_training FROM ff_top40_embeddings",
        conn
    )
    conn.close()

    if len(df) < 2:
        print("⚠️  Not enough data for visualization")
        return

    embeddings, labels, filenames, shapes = [], [], [], []

    for _, row in df.iterrows():
        try:
            vec = json.loads(row["embedding"])
            embeddings.append(vec)
            labels.append(row["label"] if row["label"] else "Unknown")
            filenames.append(row["filename"])
            shapes.append("Training" if row["is_training"] else "Test")
        except Exception as e:
            continue

    print(f"📈 Loaded {len(embeddings)} embeddings")

    # 2D PCA
    print("   Generating 2D PCA...")
    pca_2d = PCA(n_components=2)
    reduced_2d = pca_2d.fit_transform(np.array(embeddings))

    df_2d = pd.DataFrame({
        "x": reduced_2d[:, 0],
        "y": reduced_2d[:, 1],
        "label": labels,
        "filename": filenames,
        "type": shapes
    })

    color_map = {"First": "#1f77b4", "Following": "#ff7f0e", "Unknown": "#cccccc"}

    fig_2d = px.scatter(
        df_2d, x="x", y="y",
        color="label",
        symbol="type",
        color_discrete_map=color_map,
        hover_data=["filename", "label", "type"],
        title="First/Following (Top 40%) - 2D PCA",
        labels={"x": "PC1", "y": "PC2"}
    )

    output_path_2d = BASE_DIR / "results" / "ff_top40_pca_2d.html"
    pio.write_html(fig_2d, file=str(output_path_2d))
    print(f"   ✅ 2D plot saved to {output_path_2d}")

    # 3D PCA
    if len(embeddings) >= 3:
        print("   Generating 3D PCA...")
        pca_3d = PCA(n_components=3)
        reduced_3d = pca_3d.fit_transform(np.array(embeddings))

        df_3d = pd.DataFrame({
            "x": reduced_3d[:, 0],
            "y": reduced_3d[:, 1],
            "z": reduced_3d[:, 2],
            "label": labels,
            "filename": filenames,
            "type": shapes
        })

        fig_3d = px.scatter_3d(
            df_3d, x="x", y="y", z="z",
            color="label",
            symbol="type",
            color_discrete_map=color_map,
            hover_data=["filename", "label", "type"],
            title="First/Following (Top 40%) - 3D PCA",
            labels={"x": "PC1", "y": "PC2", "z": "PC3"}
        )

        output_path_3d = BASE_DIR / "results" / "ff_top40_pca_3d.html"
        pio.write_html(fig_3d, file=str(output_path_3d))
        print(f"   ✅ 3D plot saved to {output_path_3d}")

    print(f"{'='*60}\n")
    return output_path_2d


# ==================== Helper Functions ====================

def load_trained_model_top40():
    """Load the trained Top 40% model"""
    if not MODEL_PATH.exists():
        return None

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    return model


def get_model_info_top40():
    """Get Top 40% model information"""
    model = load_trained_model_top40()
    if model is None:
        return None

    return {
        "k_neighbors": model.n_neighbors,
        "n_samples": len(model._fit_X_filenames) if hasattr(model, '_fit_X_filenames') else 0,
        "model_path": str(MODEL_PATH),
        "text_percentage": f"{TEXT_PERCENTAGE * 100}%",
        "exists": True
    }
