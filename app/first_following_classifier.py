import os
import json
import pickle
import re
import numpy as np
import sqlite3
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.io as pio
import torch
from transformers import AutoTokenizer, AutoModel

from utils.pdf_text import extract_text_from_pdf
try:
    from llm_reasoning import get_gemma_reasoner
    LLM_REASONING_AVAILABLE = True
except ImportError:
    LLM_REASONING_AVAILABLE = False
    print("⚠️  LLM reasoning module not available")

# Google EmbeddingGemma model setup (local, free embedding model)
class GemmaEmbedder:
    """Wrapper for Google EmbeddingGemma model"""
    def __init__(self, model_name="google/embeddinggemma-300m"):
        # Force CPU because RTX 5050 (sm_120) requires newer PyTorch/CUDA
        # To use GPU, install PyTorch with CUDA 12.x support
        self.device = 'cpu'
        print(f"🔧 Loading EmbeddingGemma model on {self.device}...")
        print("   Note: Running on CPU. RTX 5050 requires PyTorch with CUDA 12.x support.")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.model.to(self.device)
        self.model.eval()

        print("✅ Model loaded successfully!")

    def embed_text(self, text, task_type="retrieval_document"):
        """
        Generate embedding for text using EmbeddingGemma.

        Args:
            text: Input text
            task_type: Task prefix for the model

        Returns:
            numpy array of embedding
        """
        if not text or not text.strip():
            return None

        # Add task prefix as per EmbeddingGemma requirements
        prefixed_text = f"{task_type}: {text}"

        # Tokenize with truncation
        inputs = self.tokenizer(
            prefixed_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.device)

        # Generate embedding
        with torch.no_grad():
            outputs = self.model(**inputs)
            # Use mean pooling on last hidden state
            embeddings = outputs.last_hidden_state.mean(dim=1)

        return embeddings.cpu().numpy()[0]

# Global embedder instance (lazy loaded)
_embedder = None

def get_embedder():
    """Get or create global embedder instance"""
    global _embedder
    if _embedder is None:
        _embedder = GemmaEmbedder()
    return _embedder

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_DOC_DIR = BASE_DIR / "app" / "TrainDocument"
GROUND_TRUTH_PATH = BASE_DIR / "app" / "groundtruth" / "ground_truth_actual_pages.json"
MODEL_PATH = BASE_DIR / "models" / "ff_knn_model.pkl"
RESULT_PATH = BASE_DIR / "results" / "ff_predictions.csv"
SQLITE_PATH = BASE_DIR / "results" / "embeddings_store.db"
UPLOAD_DIR = BASE_DIR / "uploads"

# Configuration
DEFAULT_K_NEIGHBORS = 3
MAX_CHARS = 12000


# ==================== Ground Truth Loading ====================

def load_ground_truth_labels():
    """
    Load ground truth labels from JSON file.
    Returns: dict mapping document_id (str) -> label (str: "First" or "Following")
    """
    with open(GROUND_TRUTH_PATH, 'r', encoding='utf-8') as f:
        labels = json.load(f)
    return labels


def extract_document_id(filename):
    """
    Extract document ID from filename pattern: Alle Belege_XXXX_txt1.txt
    Args:
        filename: Name of the file (e.g., "Alle Belege_0006_txt1.txt")
    Returns:
        document_id (str) e.g., "6", "120"
        None if pattern doesn't match
    """
    match = re.search(r'Alle Belege_(\d+)_txt1\.txt', filename)
    if match:
        # Convert "0006" to "6" to match ground truth format
        return str(int(match.group(1)))
    return None


def load_training_documents():
    """
    Load all training documents and map to ground truth labels.
    Returns:
        list of tuples [(filepath, document_id, label), ...]
    Logs warnings for missing mappings.
    """
    ground_truth = load_ground_truth_labels()
    training_data = []
    missing_labels = []
    missing_files = []

    # Check all ground truth entries for corresponding files
    for doc_id, label in ground_truth.items():
        # Construct expected filename
        expected_filename = f"Alle Belege_{int(doc_id):04d}_txt1.txt"
        filepath = TRAIN_DOC_DIR / expected_filename

        if filepath.exists():
            training_data.append((filepath, doc_id, label))
        else:
            missing_files.append(doc_id)

    if missing_files:
        print(f"⚠️  Warning: Missing files for document IDs: {missing_files[:10]}{'...' if len(missing_files) > 10 else ''}")
        print(f"   Total missing: {len(missing_files)}")

    print(f"✅ Loaded {len(training_data)} training documents with labels")

    # Count labels
    label_counts = {}
    for _, _, label in training_data:
        label_counts[label] = label_counts.get(label, 0) + 1
    print(f"   Label distribution: {label_counts}")

    return training_data


# ==================== Database Operations ====================

def initialize_ff_sqlite():
    """
    Create separate table for First/Following embeddings.
    Keeps data isolated from category classifier.
    """
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(SQLITE_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS ff_embeddings (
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
        CREATE INDEX IF NOT EXISTS idx_ff_filename
        ON ff_embeddings(filename, is_training)
    """)
    conn.commit()
    conn.close()


def insert_ff_embedding_to_sqlite(filename, document_id, label, embedding, is_training):
    """
    Insert or update First/Following embedding in database.
    """
    conn = sqlite3.connect(SQLITE_PATH)
    cursor = conn.cursor()

    # Check if exists
    cursor.execute("""
        SELECT id FROM ff_embeddings
        WHERE filename = ? AND is_training = ?
    """, (filename, int(is_training)))

    if cursor.fetchone():
        conn.close()
        return  # Already cached

    cursor.execute("""
        INSERT INTO ff_embeddings
        (filename, document_id, label, embedding, is_training)
        VALUES (?, ?, ?, ?, ?)
    """, (filename, document_id, label, json.dumps(embedding), int(is_training)))

    conn.commit()
    conn.close()


def get_ff_embedding_from_cache(filename, is_training):
    """
    Retrieve cached embedding if exists.
    Returns: (embedding, label, document_id) or (None, None, None)
    """
    conn = sqlite3.connect(SQLITE_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT embedding, label, document_id
        FROM ff_embeddings
        WHERE filename = ? AND is_training = ?
    """, (filename, int(is_training)))
    row = cursor.fetchone()
    conn.close()

    if row:
        return json.loads(row[0]), row[1], row[2]
    return None, None, None


# ==================== Text Processing & Embedding ====================

def read_txt_file(filepath):
    """
    Read text content from TXT file.
    Args:
        filepath: Path to TXT file
    Returns:
        str: File content
    """
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()
    return text


def chunk_text(text, max_chars=MAX_CHARS):
    """
    Chunk text if it exceeds max characters.
    Args:
        text: Input text
        max_chars: Maximum characters per chunk
    Returns:
        list of text chunks
    """
    if len(text) <= max_chars:
        return [text]
    return [text[i:i + max_chars] for i in range(0, len(text), max_chars)]


def get_embedding_for_text(text):
    """
    Generate embedding using Google EmbeddingGemma (local, free).
    Args:
        text: Input text content
    Returns:
        list: Embedding vector
    """
    embedder = get_embedder()
    embedding = embedder.embed_text(text[:2000])  # Limit text length
    if embedding is None:
        # Return zero vector if text is empty
        return [0.0] * 768  # EmbeddingGemma-300m has 768 dimensions
    return embedding.tolist()


def get_avg_embedding_from_chunks(text):
    """
    Generate average embedding from text chunks.
    Handles long documents by chunking and averaging.
    """
    if not text or not text.strip():
        return [0.0] * 768  # EmbeddingGemma-300m dimension

    chunks = chunk_text(text, max_chars=2000)  # Shorter chunks for local model
    embeddings = []

    embedder = get_embedder()

    for chunk in chunks:
        if chunk.strip():  # Skip empty chunks
            emb = embedder.embed_text(chunk)
            if emb is not None:
                embeddings.append(np.array(emb))

    if len(embeddings) > 1:
        avg_embedding = np.mean(embeddings, axis=0)
        return avg_embedding.tolist()
    elif len(embeddings) == 1:
        return embeddings[0].tolist()
    else:
        # Return zero vector if no valid chunks
        return [0.0] * 768


# ==================== Training Pipeline ====================

def train_ff_knn_model(k=DEFAULT_K_NEIGHBORS, progress_callback=None):
    """
    Train KNN model for First/Following classification.

    Args:
        k: Number of neighbors for KNN
        progress_callback: Optional Streamlit progress callback

    Returns:
        model: Trained KNeighborsClassifier
        stats: Dictionary with training statistics
    """
    print(f"\n{'='*60}")
    print("🚀 Starting First/Following Classifier Training")
    print(f"{'='*60}\n")

    initialize_ff_sqlite()

    X, y, filenames, doc_ids = [], [], [], []
    training_docs = load_training_documents()

    total_docs = len(training_docs)
    print(f"📚 Processing {total_docs} training documents...\n")

    for idx, (filepath, doc_id, label) in enumerate(tqdm(training_docs, desc="Generating embeddings")):
        # Update progress if callback provided
        if progress_callback:
            progress_callback((idx + 1) / total_docs)

        embedding = None

        # Check cache first
        cached_emb, cached_label, _ = get_ff_embedding_from_cache(
            filepath.name, is_training=True
        )

        if cached_emb:
            embedding = cached_emb
            # print(f"✓ Using cached embedding for {filepath.name}")
        else:
            # Read text and generate embedding
            try:
                text = read_txt_file(filepath)
                if not text or not text.strip():
                    print(f"⚠️  Empty file: {filepath.name}")
                    continue

                embedding = get_avg_embedding_from_chunks(text)

                # Validate embedding
                if embedding is None or len(embedding) == 0:
                    print(f"⚠️  Failed to generate embedding for {filepath.name}")
                    continue

                # Cache the embedding
                insert_ff_embedding_to_sqlite(
                    filepath.name, doc_id, label, embedding, True
                )
                # print(f"✓ Generated embedding for {filepath.name}")
            except Exception as e:
                print(f"❌ Error processing {filepath.name}: {e}")
                import traceback
                traceback.print_exc()
                continue

        # Only add if we have a valid embedding
        if embedding is not None and len(embedding) > 0:
            X.append(embedding)
            y.append(label)
            filenames.append(filepath.name)
            doc_ids.append(doc_id)

    print(f"\n✅ Embeddings complete: {len(X)} documents processed")

    # Validate we have training data
    if len(X) == 0:
        raise ValueError("❌ No embeddings were generated! Check that training documents contain text.")

    # Train KNN model
    print(f"\n🎯 Training KNN classifier (k={k})...")
    model = KNeighborsClassifier(n_neighbors=k, metric='cosine')

    # Convert to numpy array to ensure proper format
    X = np.array(X)
    y = np.array(y)

    print(f"   Training data shape: X={X.shape}, y={y.shape}")
    model.fit(X, y)

    # Store metadata with model
    model._fit_X_filenames = filenames
    model._fit_X_doc_ids = doc_ids
    model._fit_X_embeddings = X.tolist()  # Convert back to list for storage

    # Save model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    print(f"💾 Model saved to {MODEL_PATH}")

    # Calculate statistics
    label_counts = pd.Series(y).value_counts()
    stats = {
        "total_documents": len(training_docs),
        "documents_processed": len(X),
        "first_count": int(label_counts.get("First", 0)),
        "following_count": int(label_counts.get("Following", 0)),
        "k_neighbors": k,
        "embedding_dimension": len(X[0]) if len(X) > 0 else 0
    }

    print(f"\n{'='*60}")
    print("📊 Training Statistics:")
    print(f"{'='*60}")
    for key, value in stats.items():
        print(f"   {key}: {value}")
    print(f"{'='*60}\n")

    return model, stats


# ==================== Classification Pipeline ====================

def classify_ff_test_documents(model, test_dir=None, with_reasoning=False):
    """
    Classify test documents as First or Following.

    Args:
        model: Trained KNN model
        test_dir: Path to test documents (default: uploads/test)
        with_reasoning: If True, generate LLM explanations for classifications

    Returns:
        results: List of tuples [(filename, predicted_label, confidence), ...]
        predictions_df: Pandas DataFrame with detailed results
    """
    if test_dir is None:
        test_dir = UPLOAD_DIR / "test"

    print(f"\n{'='*60}")
    print("🔍 Classifying Test Documents")
    print(f"{'='*60}\n")

    X_test, filenames, embeddings = [], [], []

    # Support both PDF and TXT test files
    test_files = list(test_dir.glob("*.pdf")) + list(test_dir.glob("*.txt"))

    if not test_files:
        print("⚠️  No test files found")
        return [], pd.DataFrame()

    print(f"📄 Processing {len(test_files)} test files...\n")

    document_texts = {}  # Store document texts for reasoning

    for file in tqdm(test_files, desc="Generating embeddings"):
        # Check cache
        cached_emb, _, _ = get_ff_embedding_from_cache(file.name, is_training=False)

        text = None
        if cached_emb:
            embedding = cached_emb
            # If we need reasoning, we must read the text even if embedding is cached
            if with_reasoning:
                try:
                    if file.suffix == '.pdf':
                        text = extract_text_from_pdf(file)
                    else:
                        text = read_txt_file(file)
                except Exception as e:
                    print(f"⚠️  Could not read text for {file.name}: {e}")
        else:
            # Generate embedding
            try:
                if file.suffix == '.pdf':
                    text = extract_text_from_pdf(file)
                else:
                    text = read_txt_file(file)

                embedding = get_avg_embedding_from_chunks(text)
                insert_ff_embedding_to_sqlite(
                    file.name, None, None, embedding, False
                )
            except Exception as e:
                print(f"❌ Error processing {file.name}: {e}")
                continue

        X_test.append(embedding)
        filenames.append(file.name)
        embeddings.append(embedding)

        # Store text for reasoning if available
        if text:
            document_texts[file.name] = text

    # Predict
    print(f"\n🎯 Making predictions...")
    predicted_labels = model.predict(X_test)

    # Get neighbor information for each prediction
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
        # Get k-nearest neighbors
        distances, indices = model.kneighbors([X_test[i]], n_neighbors=min(3, len(model._fit_X_filenames)))

        # Calculate confidence (average similarity to top-k neighbors)
        similarities = [1 - dist for dist in distances[0]]
        confidence = np.mean(similarities)

        # Get neighbor details
        neighbor_filenames = [model._fit_X_filenames[idx] for idx in indices[0]]
        neighbor_labels = [model.predict([model._fit_X_embeddings[idx]])[0] for idx in indices[0]]

        results.append((filename, pred_label, confidence))

        # Generate reasoning if requested
        reasoning = ""
        if with_reasoning and reasoner and filename in document_texts:
            print(f"   Generating reasoning for {filename}...")
            try:
                reasoning = reasoner.generate_reasoning(
                    document_text=document_texts[filename],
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

    # Save results
    predictions_df = pd.DataFrame(predictions_data)
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(RESULT_PATH, index=False)

    print(f"\n✅ Classification complete!")
    print(f"💾 Results saved to {RESULT_PATH}")

    # Print summary
    label_counts = predictions_df['PredictedLabel'].value_counts()
    print(f"\n{'='*60}")
    print("📊 Classification Summary:")
    print(f"{'='*60}")
    for label, count in label_counts.items():
        print(f"   {label}: {count}")
    print(f"{'='*60}\n")

    return results, predictions_df


def classify_single_document(model, filepath, with_reasoning=False):
    """
    Classify a single document.
    Useful for real-time classification in UI.

    Args:
        model: Trained KNN model
        filepath: Path to document
        with_reasoning: If True, generate LLM explanation

    Returns:
        dict with prediction, confidence, neighbors, similarities, and optionally reasoning
    """
    # Read and embed
    try:
        if filepath.suffix == '.pdf':
            text = extract_text_from_pdf(filepath)
        else:
            text = read_txt_file(filepath)

        embedding = get_avg_embedding_from_chunks(text)
    except Exception as e:
        return {
            "error": str(e),
            "prediction": None,
            "confidence": 0
        }

    # Predict
    prediction = model.predict([embedding])[0]

    # Get neighbors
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


# ==================== Visualization ====================

def generate_ff_pca_visualization():
    """
    Generate 2D and 3D PCA visualizations for First/Following classification.
    """
    print(f"\n{'='*60}")
    print("📊 Generating PCA Visualizations")
    print(f"{'='*60}\n")

    conn = sqlite3.connect(SQLITE_PATH)
    df = pd.read_sql_query(
        "SELECT filename, label, embedding, is_training FROM ff_embeddings",
        conn
    )
    conn.close()

    if len(df) < 2:
        print("⚠️  Not enough data for visualization (need at least 2 embeddings)")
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
            print(f"⚠️  Error loading embedding for {row['filename']}: {e}")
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

    # Color mapping
    color_map = {"First": "#1f77b4", "Following": "#ff7f0e", "Unknown": "#cccccc"}

    fig_2d = px.scatter(
        df_2d, x="x", y="y",
        color="label",
        symbol="type",
        color_discrete_map=color_map,
        hover_data=["filename", "label", "type"],
        title="First/Following Classification - 2D PCA",
        labels={"x": "PC1", "y": "PC2"}
    )

    output_path_2d = BASE_DIR / "results" / "ff_pca_2d.html"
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
            title="First/Following Classification - 3D PCA",
            labels={"x": "PC1", "y": "PC2", "z": "PC3"}
        )

        output_path_3d = BASE_DIR / "results" / "ff_pca_3d.html"
        pio.write_html(fig_3d, file=str(output_path_3d))
        print(f"   ✅ 3D plot saved to {output_path_3d}")

    print(f"{'='*60}\n")
    return output_path_2d


# ==================== Helper Functions ====================

def load_trained_model():
    """
    Load the trained First/Following model.
    Returns: model or None if not found
    """
    if not MODEL_PATH.exists():
        return None

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    return model


def get_model_info():
    """
    Get information about the trained model.
    Returns: dict with model info or None
    """
    model = load_trained_model()
    if model is None:
        return None

    return {
        "k_neighbors": model.n_neighbors,
        "n_samples": len(model._fit_X_filenames) if hasattr(model, '_fit_X_filenames') else 0,
        "model_path": str(MODEL_PATH),
        "exists": True
    }
