import io
import os
import sys
import base64
import pandas as pd
import streamlit as st
import plotly.express as px
from pathlib import Path
import streamlit.components.v1 as components
import zipfile

# 🔻 Set paths
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import utils.file_handler as file_handler
import classifier as classifier
import visualize_classification
import first_following_classifier as ff_clf
import first_following_classifier_top40 as ff_top40_clf
from azuresearchclienttrail import classify_invoices_with_vector_search

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
RESULT_CSV = BASE_DIR / "results" / "predictions.csv"
AZURE_CSV = BASE_DIR / "results" / "predictions_enriched_with_top3_similarity.csv"
INVOICE_DIR = BASE_DIR / "uploads" / "test"
PLOT_2D_HTML = BASE_DIR / "results" / "2D_Predicted_vs_Train_Similarity.html"
PLOT_3D_HTML = BASE_DIR / "results" / "3D_Predicted_vs_Train_Similarity.html"
CLASSIFIED_DIR = BASE_DIR / "classified"

st.set_page_config(page_title="Unified Invoice App", layout="wide")

tab1, tab2, tab3, tab4 = st.tabs([
    "\U0001F4E5 Upload & Classify",
    "\U0001F4CA Dashboard",
    "\U0001F4C4 First/Following (Full)",
    "\U0001F3AF First/Following (Top 40%)"
])

# === Function to Create ZIP of All Classified PDFs ===
def create_classified_zip():
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zipf:
        for label_folder in CLASSIFIED_DIR.glob("*"):
            if label_folder.is_dir():
                for pdf in label_folder.glob("*.pdf"):
                    arcname = f"{label_folder.name}/{pdf.name}"
                    zipf.write(pdf, arcname)
    zip_buffer.seek(0)
    return zip_buffer

# ================== Tab 1: Upload & Classify ==================
with tab1:
    st.header("\U0001F4DA Upload Training Data")
    label = st.selectbox("Select Label/Category", ["healthcare", "capitalincome", "craftsman", "energy", "other"])
    train_files = st.file_uploader("Upload .pdf or .txt files for training", type=["pdf", "txt"], accept_multiple_files=True, key="train_upload")

    if train_files:
        file_handler.save_training_files(label, train_files)
        st.success(f"✅ Uploaded {len(train_files)} training files to '{label}' category.")

    st.header("\U0001F4C4 Upload Invoices to Classify")
    test_files = st.file_uploader("Upload invoice documents (.pdf only)", type=["pdf"], accept_multiple_files=True, key="test_upload")

    if test_files:
        file_handler.save_test_files(test_files)
        st.success(f"✅ Uploaded {len(test_files)} invoices for classification.")

    st.header("\U0001F4C2 Folder Preview")
    if st.button("Show Uploaded Data"):
        file_handler.show_uploaded_files()

    if st.button("\U0001F50D Train & Classify using KNN"):
        with st.spinner("Generating embeddings and training model..."):
            model = classifier.train_knn_model()
            results, predicted_labels = classifier.classify_test_documents(model)
            classifier.perform_pca()
        st.success("✅ Classification complete!")
        st.write("**Results:**")
        for fname, label in results:
            st.markdown(f"- `{fname}` → **{label}**")

    if st.button("\U0001F4CA Generate Visualizations"):
        with st.spinner("Generating visualizations..."):
            visualize_classification.generate_visualization()
        st.success("✅ Visualizations created. Check the Dashboard tab.")

    if st.button("\U0001F310 Run Azure Vector Search Classification"):
        with st.spinner("Classifying with Azure AI Search..."):
            classify_invoices_with_vector_search()
        st.success("✅ Azure classification complete! Check the Dashboard tab.")

# ================== Tab 2: Dashboard ==================
with tab2:
    st.title("\U0001F4CA Invoice Classification Dashboard")

    @st.cache_data
    def load_data():
        df = pd.read_csv(RESULT_CSV)
        df['Filename'] = df['Filename'].str.replace('.pdf', '', regex=False)
        df['PredictedLabel'] = df['PredictedLabel'].astype(str).str.strip().str.lower()
        return df

    df = load_data()

    # Sidebar selector
    st.sidebar.header("\U0001F4C4 Invoice List")
    search_term = st.sidebar.text_input("\U0001F50D Search Invoice Filename")
    filtered_df = df[df['Filename'].str.contains(search_term, case=False, na=False)] if search_term else df
    selected_invoice = st.sidebar.selectbox("Select an Invoice", filtered_df['Filename'].tolist()) if not filtered_df.empty else None

    if selected_invoice:
        invoice_row = df[df['Filename'] == selected_invoice].iloc[0]
        st.sidebar.markdown(f"**Predicted Label (KNN):** `{invoice_row['PredictedLabel']}`")
        st.sidebar.markdown(f"**Top Neighbors:** `{invoice_row['TopNeighbors']}`")
        if 'TopSimilarities' in invoice_row:
            st.sidebar.markdown(f"**Similarities:** `{invoice_row['TopSimilarities']}`")

    # Visualization
    subtab1, subtab2 = st.tabs(["2D Plot", "3D Plot"])
    with subtab1:
        st.subheader("\U0001F4CD 2D PCA Visualization")
        if PLOT_2D_HTML.exists():
            with open(PLOT_2D_HTML, 'r', encoding='utf-8') as f:
                html_content = f.read()
            components.html(html_content, height=600, scrolling=True)
        else:
            st.warning("2D plot not found.")

    with subtab2:
        st.subheader("\U0001F4CD 3D PCA Visualization")
        if PLOT_3D_HTML.exists():
            with open(PLOT_3D_HTML, 'r', encoding='utf-8') as f:
                html_content = f.read()
            components.html(html_content, height=700, scrolling=True, width=1100)
        else:
            st.warning("3D plot not found.")

    # Summary
    st.subheader("\U0001F4CA Classification Summary (KNN)")
    label_counts = df['PredictedLabel'].value_counts()
    fig_summary = px.bar(label_counts, x=label_counts.index, y=label_counts.values,
                         labels={'x': 'Label', 'y': 'Document Count'}, title="Documents per Category")
    st.plotly_chart(fig_summary, use_container_width=True)

    # Azure Comparison Section
    st.subheader("\U0001F9FE Model Comparison: KNN vs Azure AI Search")
    if AZURE_CSV.exists():
        df_azure = pd.read_csv(AZURE_CSV)
        df_merged = pd.merge(df, df_azure, on="Filename", suffixes=("_KNN", "_Azure"))

        st.write("🔁 Merged Predictions")
        st.dataframe(df_merged[["Filename", "PredictedLabel_KNN", "PredictedLabel_Azure", "TopNeighbors_Azure", "TopSimilarities_Azure"]])

        label_diff = (
            df_merged["PredictedLabel_KNN"].astype(str).str.lower() !=
            df_merged["PredictedLabel_Azure"].astype(str).str.lower()
        ).sum()

        st.info(f"🔎 Mismatches between KNN and Azure predictions: **{label_diff}** out of {len(df_merged)}")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**KNN Prediction Distribution**")
            fig_knn = px.histogram(df_merged, x="PredictedLabel_KNN", title="KNN")
            st.plotly_chart(fig_knn, use_container_width=True)

        with col2:
            st.markdown("**Azure AI Search Prediction Distribution**")
            fig_azure = px.histogram(df_merged, x="PredictedLabel_Azure", title="Azure AI Search")
            st.plotly_chart(fig_azure, use_container_width=True)

        st.download_button("\U0001F4C5 Download Comparison CSV", df_merged.to_csv(index=False), file_name="KNN_vs_Azure.csv", mime="text/csv")
    else:
        st.warning("Azure AI Search result file not found. Please run Azure classification from Tab 1.")

    st.subheader("\U0001F4E5 Export Predictions as CSV")
    st.download_button("\U0001F4C4 Download Full Predictions CSV", df.to_csv(index=False), file_name="classified_invoices.csv", mime="text/csv")

# ================== Tab 3: First/Following Classifier ==================
with tab3:
    st.title("\U0001F4C4 First/Following Document Classifier")
    st.markdown("""
    This classifier determines whether a document is a **First** page or
    a **Following** page using **Google EmbeddingGemma** (local, free embeddings) and ground truth labels.

    **Embedding Model:** `google/embeddinggemma-300m` (768 dimensions, runs locally)
    **Training Documents:** `app/TrainDocument/` (120 text files)
    **Ground Truth Labels:** `app/groundtruth/ground_truth_actual_pages.json`
    """)

    # Show model info if exists
    model_info = ff_clf.get_model_info()
    if model_info and model_info['exists']:
        st.info(f"✅ Model exists: **{model_info['n_samples']}** training samples, **k={model_info['k_neighbors']}**")
    else:
        st.warning("⚠️ No trained model found. Please train the model first.")

    st.markdown("---")

    # Training Section
    st.header("\U0001F393 Training")
    st.markdown("Train the KNN classifier using training documents and ground truth labels.")

    col1, col2 = st.columns(2)

    with col1:
        k_neighbors = st.number_input(
            "Number of neighbors (k)",
            min_value=1,
            max_value=10,
            value=3,
            help="Number of nearest neighbors for KNN classification"
        )

    with col2:
        st.write("")  # Spacer
        st.write("")  # Spacer
        if st.button("\U0001F52C Train First/Following Model", use_container_width=True):
            with st.spinner("Training model with Google EmbeddingGemma (local, free)..."):
                progress_bar = st.progress(0)

                def update_progress(progress):
                    progress_bar.progress(progress)

                try:
                    model, stats = ff_clf.train_ff_knn_model(k=k_neighbors, progress_callback=update_progress)

                    st.success("✅ Training complete!")

                    # Display statistics
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.metric("Total Documents", stats['documents_processed'])
                    with col_b:
                        st.metric("First Pages", stats['first_count'])
                    with col_c:
                        st.metric("Following Pages", stats['following_count'])

                    st.json(stats)
                except Exception as e:
                    st.error(f"❌ Training failed: {str(e)}")
                    st.exception(e)

    st.markdown("---")

    # Classification Section
    st.header("\U0001F50D Classify Documents")
    st.markdown("Classify test documents from `uploads/test/` as First or Following.")

    if st.button("\U0001F4CB Classify Test Documents", use_container_width=True):
        with st.spinner("Loading model and classifying documents..."):
            try:
                # Load model
                model = ff_clf.load_trained_model()

                if model is None:
                    st.error("❌ Model not found. Please train the model first.")
                else:
                    results, predictions_df = ff_clf.classify_ff_test_documents(model)

                    if len(results) == 0:
                        st.warning("⚠️ No test documents found in uploads/test/")
                    else:
                        st.success(f"✅ Classified {len(results)} documents!")

                        # Display results
                        st.subheader("Classification Results")
                        st.dataframe(predictions_df, use_container_width=True)

                        # Summary statistics
                        st.subheader("Summary")
                        label_counts = predictions_df['PredictedLabel'].value_counts()
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("First Pages", label_counts.get("First", 0))
                        with col2:
                            st.metric("Following Pages", label_counts.get("Following", 0))

                        # Download button
                        st.download_button(
                            "\U0001F4E5 Download Results CSV",
                            predictions_df.to_csv(index=False),
                            file_name="ff_classification_results.csv",
                            mime="text/csv"
                        )
            except Exception as e:
                st.error(f"❌ Classification failed: {str(e)}")
                st.exception(e)

    st.markdown("---")

    # Upload & Classify Individual Document
    st.header("\U0001F4E4 Upload Single Document")
    st.markdown("Upload a PDF or TXT file to classify it as First or Following.")

    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["pdf", "txt"],
        key="ff_single_upload",
        help="Upload a single document for instant classification"
    )

    if uploaded_file and st.button("Classify Uploaded Document"):
        with st.spinner("Processing..."):
            try:
                # Load model
                model = ff_clf.load_trained_model()

                if model is None:
                    st.error("❌ Model not found. Please train the model first.")
                else:
                    # Save temp file
                    temp_dir = BASE_DIR / "temp"
                    temp_dir.mkdir(exist_ok=True)
                    temp_path = temp_dir / uploaded_file.name

                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    # Classify
                    result = ff_clf.classify_single_document(model, temp_path)

                    if "error" in result:
                        st.error(f"❌ Error: {result['error']}")
                    else:
                        # Display result
                        st.success(f"✅ Classification: **{result['prediction']}**")
                        st.metric("Confidence", f"{result['confidence']:.2%}")

                        st.subheader("Top 3 Similar Training Documents")
                        for i, (neighbor, sim) in enumerate(
                            zip(result['neighbors'], result['similarities']), 1
                        ):
                            st.markdown(f"{i}. `{neighbor}` - Similarity: **{sim:.4f}**")

                    # Clean up temp file
                    if temp_path.exists():
                        temp_path.unlink()

            except Exception as e:
                st.error(f"❌ Classification failed: {str(e)}")
                st.exception(e)

    st.markdown("---")

    # Visualization Section
    st.header("\U0001F4CA Visualization")
    st.markdown("Generate PCA visualizations to see the embedding space distribution.")

    if st.button("\U0001F4C8 Generate First/Following PCA Plot", use_container_width=True):
        with st.spinner("Generating visualization..."):
            try:
                plot_path = ff_clf.generate_ff_pca_visualization()
                st.success("✅ Visualization generated!")

                # Display plot
                ff_plot_2d = BASE_DIR / "results" / "ff_pca_2d.html"
                ff_plot_3d = BASE_DIR / "results" / "ff_pca_3d.html"

                viz_tab1, viz_tab2 = st.tabs(["2D PCA", "3D PCA"])

                with viz_tab1:
                    if ff_plot_2d.exists():
                        with open(ff_plot_2d, 'r', encoding='utf-8') as f:
                            html_content = f.read()
                        components.html(html_content, height=600, scrolling=True)
                    else:
                        st.warning("2D plot not generated.")

                with viz_tab2:
                    if ff_plot_3d.exists():
                        with open(ff_plot_3d, 'r', encoding='utf-8') as f:
                            html_content = f.read()
                        components.html(html_content, height=700, scrolling=True, width=1100)
                    else:
                        st.info("3D plot requires at least 3 embeddings.")

            except Exception as e:
                st.error(f"❌ Visualization failed: {str(e)}")
                st.exception(e)

# ================== Tab 4: Top 40% First/Following Classifier ==================
with tab4:
    st.title("\U0001F3AF First/Following Classifier (Top 40%)")
    st.markdown("""
    This classifier uses only the **first 40% of document text** (headers/top portion) for classification.
    This approach is more efficient and often more accurate since document headers are most distinctive.

    **Embedding Model:** `google/embeddinggemma-300m` (768 dimensions, runs locally on CPU)
    **Text Used:** Top 40% of each document
    **Training Documents:** `app/TrainDocument/` (120 text files)
    **Ground Truth Labels:** `app/groundtruth/ground_truth_actual_pages.json`
    """)

    # Show model info
    model_info = ff_top40_clf.get_model_info_top40()
    if model_info and model_info['exists']:
        st.info(f"✅ Top 40% Model: **{model_info['n_samples']}** samples, **k={model_info['k_neighbors']}**, using **{model_info['text_percentage']}**")
    else:
        st.warning("⚠️ No Top 40% model trained yet. Train below.")

    st.markdown("---")

    # Training
    st.header("\U0001F393 Training")
    col1, col2 = st.columns(2)

    with col1:
        k_top40 = st.number_input("Number of neighbors (k)", 1, 10, 3, key="k_top40")

    with col2:
        st.write("")
        st.write("")
        if st.button("\U0001F52C Train Top 40% Model", width='stretch'):
            with st.spinner("Training with top 40% using Google EmbeddingGemma..."):
                progress_bar = st.progress(0)

                def update_progress(p):
                    progress_bar.progress(p)

                try:
                    model, stats = ff_top40_clf.train_ff_top40_knn_model(k=k_top40, progress_callback=update_progress)
                    st.success("✅ Top 40% model trained!")

                    col_a, col_b, col_c, col_d = st.columns(4)
                    col_a.metric("Total", stats['documents_processed'])
                    col_b.metric("First", stats['first_count'])
                    col_c.metric("Following", stats['following_count'])
                    col_d.metric("Text Used", stats['text_percentage_used'])

                    st.json(stats)
                except Exception as e:
                    st.error(f"❌ Training failed: {str(e)}")
                    st.exception(e)

    st.markdown("---")

    # Classification
    st.header("\U0001F50D Classify Documents")
    if st.button("\U0001F4CB Classify with Top 40% Model", width='stretch'):
        with st.spinner("Classifying..."):
            try:
                model = ff_top40_clf.load_trained_model_top40()
                if not model:
                    st.error("❌ Train model first")
                else:
                    results, df = ff_top40_clf.classify_ff_top40_test_documents(model)
                    if len(results) == 0:
                        st.warning("⚠️ No test documents")
                    else:
                        st.success(f"✅ Classified {len(results)} documents!")
                        st.dataframe(df, width='stretch')

                        lc = df['PredictedLabel'].value_counts()
                        col1, col2 = st.columns(2)
                        col1.metric("First", lc.get("First", 0))
                        col2.metric("Following", lc.get("Following", 0))

                        st.download_button(
                            "\U0001F4E5 Download CSV",
                            df.to_csv(index=False),
                            file_name="ff_top40_results.csv",
                            mime="text/csv"
                        )
            except Exception as e:
                st.error(f"❌ Failed: {str(e)}")
                st.exception(e)

    st.markdown("---")

    # Single upload
    st.header("\U0001F4E4 Single Upload")
    uploaded = st.file_uploader("Upload file", ["pdf", "txt"], key="ff_top40_upload")

    if uploaded and st.button("Classify Single"):
        with st.spinner("Processing..."):
            try:
                model = ff_top40_clf.load_trained_model_top40()
                if not model:
                    st.error("❌ Train first")
                else:
                    temp_dir = BASE_DIR / "temp"
                    temp_dir.mkdir(exist_ok=True)
                    temp_path = temp_dir / uploaded.name

                    with open(temp_path, "wb") as f:
                        f.write(uploaded.getbuffer())

                    result = ff_top40_clf.classify_single_document_top40(model, temp_path)

                    if "error" in result:
                        st.error(f"❌ {result['error']}")
                    else:
                        st.success(f"✅ **{result['prediction']}**")
                        st.metric("Confidence", f"{result['confidence']:.2%}")

                        st.subheader("Top 3 Similar")
                        for i, (n, s) in enumerate(zip(result['neighbors'], result['similarities']), 1):
                            st.markdown(f"{i}. `{n}` - **{s:.4f}**")

                    if temp_path.exists():
                        temp_path.unlink()
            except Exception as e:
                st.error(f"❌ {str(e)}")
                st.exception(e)

    st.markdown("---")

    # Visualization
    st.header("\U0001F4CA Visualization")
    if st.button("\U0001F4C8 Generate Top 40% PCA", width='stretch'):
        with st.spinner("Generating..."):
            try:
                ff_top40_clf.generate_ff_top40_pca_visualization()
                st.success("✅ Generated!")

                plot_2d = BASE_DIR / "results" / "ff_top40_pca_2d.html"
                plot_3d = BASE_DIR / "results" / "ff_top40_pca_3d.html"

                viz1, viz2 = st.tabs(["2D", "3D"])

                with viz1:
                    if plot_2d.exists():
                        with open(plot_2d, 'r') as f:
                            components.html(f.read(), height=600, scrolling=True)

                with viz2:
                    if plot_3d.exists():
                        with open(plot_3d, 'r') as f:
                            components.html(f.read(), height=700, scrolling=True, width=1100)
            except Exception as e:
                st.error(f"❌ {str(e)}")
                st.exception(e)
