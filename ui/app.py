"""
Streamlit Web Interface for Smart Document Classifier
Run with: streamlit run ui/app.py
"""
''
import os
import sys
import json
import tempfile
from pathlib import Path

import streamlit as st
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import validate_folder_structure

st.set_page_config(
    page_title="Smart Document Classifier",
    page_icon="📄",
    layout="wide"
)


def show_training_page():
    """Training interface."""
    st.markdown("## 🎓 Train Model")
    st.markdown("Train a new document classification model.")
    
    data_dir = st.text_input(
        "📁 Training Data Directory",
        placeholder="C:/path/to/training_data",
        help="Full path to folder with category subfolders containing PDFs"
    )
    
    if data_dir:
        clean_path = data_dir.strip().strip('"').strip("'")
        validation = validate_folder_structure(clean_path)
        
        if validation['valid']:
            st.success(f"✓ Valid! Found {validation['total_pdfs']} PDFs in {len(validation['categories'])} categories")
            for cat, info in validation['categories'].items():
                st.write(f"  - **{cat}**: {info['pdf_count']} PDFs")
        else:
            st.error(f"✗ {validation['error']}")
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        epochs = st.number_input("Epochs", 1, 200, 50)
        batch_size = st.selectbox("Batch Size", [4, 8, 16, 32], index=1)
    with col2:
        learning_rate = st.select_slider("Learning Rate", [0.0001, 0.0005, 0.001, 0.005], value=0.001)
        model_dir = st.text_input("Model Output Directory", value="models/")
    with col3:
        early_stopping = st.checkbox("Early Stopping", value=True)
    
    if st.button("🚀 Start Training", type="primary", use_container_width=True):
        if not data_dir:
            st.error("Please specify training data directory")
            return
        
        clean_path = data_dir.strip().strip('"').strip("'")
        
        if not Path(clean_path).exists():
            st.error(f"Directory not found: {clean_path}")
            return
        
        progress = st.progress(0)
        status = st.empty()
        
        try:
            from src.trainer import DocumentClassifierTrainer
            
            status.text("Initializing trainer...")
            progress.progress(5)
            
            trainer = DocumentClassifierTrainer(
                data_dir=clean_path,
                model_dir=model_dir,
                config_path="config.yaml"
            )
            
            trainer.epochs = epochs
            trainer.batch_size = batch_size
            trainer.learning_rate = learning_rate
            trainer.early_stopping_enabled = early_stopping
            
            status.text("Loading and preparing data...")
            progress.progress(10)
            trainer.prepare_data()
            
            status.text("Building model...")
            progress.progress(20)
            trainer.build_model()
            
            status.text("Training model (this may take a while)...")
            results = trainer.train()
            
            progress.progress(100)
            status.text("Training complete!")
            
            st.success("✓ Training completed!")

            col1, col2, col3 = st.columns(3)
            col1.metric("Best Val Accuracy", f"{results['best_val_accuracy']:.2%}")
            col2.metric("Test Accuracy", f"{results['test_results']['accuracy']:.2%}")
            col3.metric("Test F1 Score", f"{results['test_results']['f1']:.2%}")

            st.info(f"Model saved to: {model_dir}")

            # Display training visualizations
            viz_dir = Path(model_dir) / "visualizations"
            chart_files = [
                ("Training History", viz_dir / "training_history.png"),
                ("Confusion Matrix", viz_dir / "confusion_matrix.png"),
                ("Learning Rate Schedule", viz_dir / "learning_rate.png"),
            ]
            available_charts = [(name, path) for name, path in chart_files if path.exists()]
            if available_charts:
                st.markdown("### 📊 Training Visualizations")
                for name, path in available_charts:
                    st.markdown(f"**{name}**")
                    st.image(str(path), use_container_width=True)
            
        except Exception as e:
            st.error(f"Training failed: {e}")
            st.exception(e)


def show_classification_page():
    """Classification interface."""
    st.markdown("## 🔍 Classify Documents")
    
    model_dir = st.text_input("📂 Model Directory", value="models/")
    
    model_path = Path(model_dir)
    model_exists = model_path.exists() and (model_path / 'best_model.pth').exists()
    
    if model_dir:
        if model_exists:
            st.success("✓ Model found")
            config_path = model_path / 'model_config.json'
            if config_path.exists():
                with open(config_path) as f:
                    config = json.load(f)
                st.info(f"Categories: {', '.join(config.get('class_names', []))}")
        else:
            st.warning("⚠ Model not found. Train a model first.")
    
    st.markdown("---")
    
    tab1, tab2 = st.tabs(["📁 Classify Folder", "📄 Classify Single File"])
    
    with tab1:
        input_dir = st.text_input(
            "Input Folder Path",
            placeholder="C:/path/to/documents",
            help="Full path to folder containing PDFs"
        )
        
        output_dir = st.text_input("Output Folder", value="classified_output/")
        confidence = st.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)
        copy_files = st.checkbox("Copy files to category folders", value=True)
        
        if input_dir:
            clean_input = input_dir.strip().strip('"').strip("'")
            input_path = Path(clean_input)
            
            if input_path.exists():
                pdfs = list(input_path.glob("*.pdf")) + list(input_path.glob("*.PDF"))
                if pdfs:
                    st.success(f"✓ Found {len(pdfs)} PDF files")
                else:
                    st.warning("⚠ No PDF files found")
            else:
                st.error(f"✗ Folder not found: {clean_input}")
        
        if st.button("🚀 Classify Folder", type="primary", use_container_width=True):
            if not model_exists:
                st.error("Model not found")
                return
            
            if not input_dir:
                st.error("Specify input folder")
                return
            
            clean_input = input_dir.strip().strip('"').strip("'")
            
            if not Path(clean_input).exists():
                st.error(f"Folder not found: {clean_input}")
                return
            
            with st.spinner("Classifying..."):
                try:
                    from src.classifier import DocumentClassifier
                    
                    classifier = DocumentClassifier(
                        model_path=model_dir,
                        config_path="config.yaml",
                        confidence_threshold=confidence
                    )
                    
                    summary = classifier.classify_folder(
                        input_dir=clean_input,
                        output_dir=output_dir if output_dir else None,
                        copy_files=copy_files,
                        generate_report=True,
                        show_progress=False
                    )
                    
                    st.success("✓ Classification complete!")
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Total", summary.get('total', 0))
                    col2.metric("Classified", summary.get('classified', 0))
                    col3.metric("Errors", summary.get('errors', 0))
                    
                    if summary.get('by_category'):
                        st.markdown("**Results by Category:**")
                        df = pd.DataFrame([
                            {"Category": cat, "Count": count}
                            for cat, count in summary['by_category'].items()
                            if count > 0
                        ])
                        st.dataframe(df, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Classification failed: {e}")
                    st.exception(e)
    
    with tab2:
        uploaded_file = st.file_uploader("Upload PDF", type=['pdf'])
        
        if uploaded_file:
            st.info(f"Uploaded: {uploaded_file.name}")
            
            if st.button("🔍 Classify Document", type="primary", use_container_width=True):
                if not model_exists:
                    st.error("Model not found")
                    return
                
                with st.spinner("Classifying..."):
                    try:
                        from src.classifier import DocumentClassifier
                        
                        # Save temp file
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
                            tmp.write(uploaded_file.getvalue())
                            tmp_path = tmp.name
                        
                        classifier = DocumentClassifier(
                            model_path=model_dir,
                            config_path="config.yaml"
                        )
                        
                        result = classifier.classify(tmp_path)
                        
                        # Cleanup
                        try:
                            os.unlink(tmp_path)
                        except:
                            pass
                        
                        if result.get('error'):
                            st.error(f"Error: {result['error']}")
                        else:
                            st.success(f"**Predicted: {result['predicted_category']}**")
                            
                            col1, col2 = st.columns(2)
                            col1.metric("Confidence", f"{result['confidence']:.1%}")
                            
                            # Handle both 'is_uncertain' and 'is_low_confidence' keys
                            is_uncertain = result.get('is_uncertain', result.get('is_low_confidence', False))
                            col2.metric("Status", "Uncertain" if is_uncertain else "Certain")
                            
                            if result.get('all_probabilities'):
                                st.markdown("**All Probabilities:**")
                                probs_df = pd.DataFrame([
                                    {"Category": cat, "Probability": f"{prob:.1%}"}
                                    for cat, prob in sorted(result['all_probabilities'].items(), key=lambda x: -x[1])
                                ])
                                st.dataframe(probs_df, use_container_width=True)
                            
                    except Exception as e:
                        st.error(f"Error: {e}")
                        st.exception(e)


def show_help_page():
    """Help page."""
    st.markdown("## 📚 Help")
    
    st.markdown("""
    ### Quick Start
    
    1. **Prepare Training Data**
       ```
       training_data/
       ├── category1/
       │   ├── doc1.pdf
       │   └── doc2.pdf
       └── category2/
           └── doc3.pdf
       ```
    
    **⚠️ IMPORTANT: You need at least 2 category folders!**
    
    2. **Train Model**
       - Go to "Train Model" tab
       - Enter full path to training folder
       - Click "Start Training"
    
    3. **Classify Documents**
       - Go to "Classify Documents" tab
       - Upload a PDF or enter folder path
       - Click "Classify"
    
    ### Troubleshooting
    
    | Error | Cause | Solution |
    |-------|-------|----------|
    | "Folder not found" | Wrong path | Enter full path (e.g., `C:\\Users\\name\\Documents\\pdfs`) |
    | "Model not found" | No trained model | Train a model first |
    | "All files in errors" | Trained with 1 category | Retrain with 2+ categories |
    | Low confidence | Document different from training | Add more training data |
    """)


def main():
    st.sidebar.markdown("# 📄 Smart Doc Classifier")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio("Navigation", ["🎓 Train", "🔍 Classify", "📚 Help"])
    
    st.sidebar.markdown("---")
    model_path = Path("models/")
    if model_path.exists() and (model_path / 'best_model.pth').exists():
        st.sidebar.success("✓ Model ready")
    else:
        st.sidebar.warning("⚠ No model")
    
    if page == "🎓 Train":
        show_training_page()
    elif page == "🔍 Classify":
        show_classification_page()
    else:
        show_help_page()


if __name__ == "__main__":
    main()