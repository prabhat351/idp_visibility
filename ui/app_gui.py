"""
Smart Document Classifier - Standalone GUI
Tkinter-based UI that works exactly like the Streamlit version.
No external web server needed - compiles to EXE without issues.
"""

import os
import sys
import json
import threading
import tempfile
from pathlib import Path
from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

# Add project root to path
if getattr(sys, 'frozen', False):
    # Running as EXE
    project_root = Path(sys._MEIPASS)
else:
    project_root = Path(__file__).parent.parent

sys.path.insert(0, str(project_root))


class SmartDocClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Document Classifier")
        self.root.geometry("900x700")
        self.root.minsize(800, 600)
        
        # Variables
        self.model_dir = tk.StringVar(value="models/")
        self.training_dir = tk.StringVar()
        self.input_dir = tk.StringVar()
        self.output_dir = tk.StringVar(value="classified_output/")
        self.confidence_threshold = tk.DoubleVar(value=0.75)
        self.epochs = tk.IntVar(value=50)
        self.batch_size = tk.IntVar(value=8)
        self.learning_rate = tk.DoubleVar(value=0.001)
        self.copy_files = tk.BooleanVar(value=True)
        self.early_stopping = tk.BooleanVar(value=True)
        
        # Classifier instance (loaded once)
        self.classifier = None
        
        self._setup_styles()
        self._create_ui()
        self._check_model_status()
    
    def _setup_styles(self):
        """Configure ttk styles."""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Custom styles
        style.configure('Title.TLabel', font=('Segoe UI', 16, 'bold'))
        style.configure('Subtitle.TLabel', font=('Segoe UI', 12))
        style.configure('Success.TLabel', foreground='green')
        style.configure('Error.TLabel', foreground='red')
        style.configure('Warning.TLabel', foreground='orange')
        style.configure('Action.TButton', font=('Segoe UI', 10, 'bold'))
    
    def _create_ui(self):
        """Create the main UI."""
        # Main container
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Header
        header = ttk.Frame(main_frame)
        header.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(header, text="📄 Smart Document Classifier", style='Title.TLabel').pack(side=tk.LEFT)
        
        self.status_label = ttk.Label(header, text="", style='Warning.TLabel')
        self.status_label.pack(side=tk.RIGHT)
        
        # Notebook (tabs)
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Create tabs
        self._create_classify_tab()
        self._create_train_tab()
        self._create_help_tab()
    
    def _create_classify_tab(self):
        """Create classification tab."""
        tab = ttk.Frame(self.notebook, padding=15)
        self.notebook.add(tab, text="🔍 Classify Documents")
        
        # Model selection
        model_frame = ttk.LabelFrame(tab, text="Model Settings", padding=10)
        model_frame.pack(fill=tk.X, pady=(0, 10))
        
        model_row = ttk.Frame(model_frame)
        model_row.pack(fill=tk.X)
        
        ttk.Label(model_row, text="Model Directory:").pack(side=tk.LEFT)
        ttk.Entry(model_row, textvariable=self.model_dir, width=50).pack(side=tk.LEFT, padx=5)
        ttk.Button(model_row, text="Browse", command=self._browse_model_dir).pack(side=tk.LEFT)
        ttk.Button(model_row, text="Load Model", command=self._load_model).pack(side=tk.LEFT, padx=5)
        
        self.model_status = ttk.Label(model_frame, text="")
        self.model_status.pack(anchor=tk.W, pady=(5, 0))
        
        self.categories_label = ttk.Label(model_frame, text="")
        self.categories_label.pack(anchor=tk.W)
        
        # Sub-notebook for classify options
        classify_notebook = ttk.Notebook(tab)
        classify_notebook.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Single file tab
        single_tab = ttk.Frame(classify_notebook, padding=10)
        classify_notebook.add(single_tab, text="📄 Single File")
        self._create_single_file_ui(single_tab)
        
        # Folder tab
        folder_tab = ttk.Frame(classify_notebook, padding=10)
        classify_notebook.add(folder_tab, text="📁 Folder")
        self._create_folder_ui(folder_tab)
    
    def _create_single_file_ui(self, parent):
        """Create single file classification UI."""
        # File selection
        file_frame = ttk.Frame(parent)
        file_frame.pack(fill=tk.X, pady=10)
        
        self.selected_file = tk.StringVar()
        ttk.Label(file_frame, text="PDF File:").pack(side=tk.LEFT)
        ttk.Entry(file_frame, textvariable=self.selected_file, width=60).pack(side=tk.LEFT, padx=5)
        ttk.Button(file_frame, text="Browse", command=self._browse_single_file).pack(side=tk.LEFT)
        
        # Classify button
        ttk.Button(parent, text="🔍 Classify Document", style='Action.TButton',
                   command=self._classify_single).pack(pady=10)
        
        # Results
        results_frame = ttk.LabelFrame(parent, text="Results", padding=10)
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        self.single_result_text = scrolledtext.ScrolledText(results_frame, height=15, width=70)
        self.single_result_text.pack(fill=tk.BOTH, expand=True)
    
    def _create_folder_ui(self, parent):
        """Create folder classification UI."""
        # Input folder
        input_frame = ttk.Frame(parent)
        input_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(input_frame, text="Input Folder:").pack(side=tk.LEFT)
        ttk.Entry(input_frame, textvariable=self.input_dir, width=50).pack(side=tk.LEFT, padx=5)
        ttk.Button(input_frame, text="Browse", command=self._browse_input_dir).pack(side=tk.LEFT)
        
        # Output folder
        output_frame = ttk.Frame(parent)
        output_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(output_frame, text="Output Folder:").pack(side=tk.LEFT)
        ttk.Entry(output_frame, textvariable=self.output_dir, width=50).pack(side=tk.LEFT, padx=5)
        ttk.Button(output_frame, text="Browse", command=self._browse_output_dir).pack(side=tk.LEFT)
        
        # Options
        options_frame = ttk.Frame(parent)
        options_frame.pack(fill=tk.X, pady=10)
        
        ttk.Label(options_frame, text="Confidence Threshold:").pack(side=tk.LEFT)
        ttk.Scale(options_frame, from_=0.0, to=1.0, variable=self.confidence_threshold,
                  orient=tk.HORIZONTAL, length=150).pack(side=tk.LEFT, padx=5)
        self.conf_display = ttk.Label(options_frame, text="0.75")
        self.conf_display.pack(side=tk.LEFT)
        self.confidence_threshold.trace('w', self._update_conf_display)
        
        ttk.Checkbutton(options_frame, text="Copy files to category folders",
                        variable=self.copy_files).pack(side=tk.LEFT, padx=20)
        
        # Classify button
        ttk.Button(parent, text="🚀 Classify Folder", style='Action.TButton',
                   command=self._classify_folder).pack(pady=10)
        
        # Progress
        self.folder_progress = ttk.Progressbar(parent, mode='determinate')
        self.folder_progress.pack(fill=tk.X, pady=5)
        
        self.folder_status = ttk.Label(parent, text="")
        self.folder_status.pack()
        
        # Results
        results_frame = ttk.LabelFrame(parent, text="Results", padding=10)
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        self.folder_result_text = scrolledtext.ScrolledText(results_frame, height=10, width=70)
        self.folder_result_text.pack(fill=tk.BOTH, expand=True)
    
    def _create_train_tab(self):
        """Create training tab."""
        tab = ttk.Frame(self.notebook, padding=15)
        self.notebook.add(tab, text="🎓 Train Model")
        
        # Training data folder
        data_frame = ttk.LabelFrame(tab, text="Training Data", padding=10)
        data_frame.pack(fill=tk.X, pady=(0, 10))
        
        data_row = ttk.Frame(data_frame)
        data_row.pack(fill=tk.X)
        
        ttk.Label(data_row, text="Training Folder:").pack(side=tk.LEFT)
        ttk.Entry(data_row, textvariable=self.training_dir, width=50).pack(side=tk.LEFT, padx=5)
        ttk.Button(data_row, text="Browse", command=self._browse_training_dir).pack(side=tk.LEFT)
        ttk.Button(data_row, text="Validate", command=self._validate_training_data).pack(side=tk.LEFT, padx=5)
        
        self.training_data_status = ttk.Label(data_frame, text="")
        self.training_data_status.pack(anchor=tk.W, pady=(5, 0))
        
        # Model output
        model_out_frame = ttk.Frame(data_frame)
        model_out_frame.pack(fill=tk.X, pady=(10, 0))
        
        ttk.Label(model_out_frame, text="Save Model To:").pack(side=tk.LEFT)
        ttk.Entry(model_out_frame, textvariable=self.model_dir, width=50).pack(side=tk.LEFT, padx=5)
        
        # Training parameters
        params_frame = ttk.LabelFrame(tab, text="Training Parameters", padding=10)
        params_frame.pack(fill=tk.X, pady=10)
        
        params_grid = ttk.Frame(params_frame)
        params_grid.pack()
        
        # Row 1
        ttk.Label(params_grid, text="Epochs:").grid(row=0, column=0, padx=5, pady=5, sticky=tk.E)
        ttk.Spinbox(params_grid, from_=1, to=200, textvariable=self.epochs, width=10).grid(row=0, column=1, padx=5)
        
        ttk.Label(params_grid, text="Batch Size:").grid(row=0, column=2, padx=5, pady=5, sticky=tk.E)
        batch_combo = ttk.Combobox(params_grid, textvariable=self.batch_size, values=[4, 8, 16, 32], width=8)
        batch_combo.grid(row=0, column=3, padx=5)
        
        # Row 2
        ttk.Label(params_grid, text="Learning Rate:").grid(row=1, column=0, padx=5, pady=5, sticky=tk.E)
        lr_combo = ttk.Combobox(params_grid, textvariable=self.learning_rate,
                                values=[0.0001, 0.0005, 0.001, 0.005], width=10)
        lr_combo.grid(row=1, column=1, padx=5)
        
        ttk.Checkbutton(params_grid, text="Early Stopping", variable=self.early_stopping).grid(
            row=1, column=2, columnspan=2, padx=5)
        
        # Train button
        ttk.Button(tab, text="🚀 Start Training", style='Action.TButton',
                   command=self._start_training).pack(pady=15)
        
        # Progress
        self.train_progress = ttk.Progressbar(tab, mode='determinate')
        self.train_progress.pack(fill=tk.X, pady=5)
        
        self.train_status = ttk.Label(tab, text="")
        self.train_status.pack()
        
        # Training log
        log_frame = ttk.LabelFrame(tab, text="Training Log", padding=10)
        log_frame.pack(fill=tk.BOTH, expand=True)
        
        self.train_log = scrolledtext.ScrolledText(log_frame, height=12, width=70)
        self.train_log.pack(fill=tk.BOTH, expand=True)
    
    def _create_help_tab(self):
        """Create help tab."""
        tab = ttk.Frame(self.notebook, padding=15)
        self.notebook.add(tab, text="📚 Help")
        
        help_text = scrolledtext.ScrolledText(tab, height=30, width=80, wrap=tk.WORD)
        help_text.pack(fill=tk.BOTH, expand=True)
        
        help_content = """
SMART DOCUMENT CLASSIFIER - HELP
================================

QUICK START
-----------

1. PREPARE TRAINING DATA
   Create folders like this:
   
   training_data/
   ├── category1/
   │   ├── doc1.pdf
   │   └── doc2.pdf
   └── category2/
       └── doc3.pdf

   ⚠️ IMPORTANT: You need at least 2 category folders!

2. TRAIN MODEL
   • Go to "Train Model" tab
   • Browse to your training data folder
   • Click "Validate" to check folder structure
   • Adjust parameters if needed
   • Click "Start Training"
   • Wait for training to complete

3. CLASSIFY DOCUMENTS
   • Go to "Classify Documents" tab
   • Make sure model is loaded (green status)
   • For single file: Browse and select PDF, click Classify
   • For folder: Enter input/output paths, click Classify Folder


TROUBLESHOOTING
---------------

"Model not found"
→ Train a model first, or browse to correct model folder

"Folder not found"
→ Enter full path (e.g., C:\\Users\\name\\Documents\\pdfs)

"All files in errors"
→ You may have trained with only 1 category. Retrain with 2+ categories.

Low confidence scores
→ The document may be very different from training data
→ Add more diverse training samples

Classification takes too long
→ Large PDFs with images take longer (OCR processing)
→ First classification loads the model (subsequent are faster)


KEYBOARD SHORTCUTS
------------------
Ctrl+O  - Open file
Ctrl+Q  - Quit application


ABOUT
-----
Smart Document Classifier v2.0
CNN-RNN Hybrid Deep Learning Model
        """
        
        help_text.insert(tk.END, help_content)
        help_text.config(state=tk.DISABLED)
    
    # ==================== HELPER METHODS ====================
    
    def _update_conf_display(self, *args):
        """Update confidence threshold display."""
        self.conf_display.config(text=f"{self.confidence_threshold.get():.2f}")
    
    def _check_model_status(self):
        """Check if model exists and update status."""
        model_path = Path(self.model_dir.get())
        if model_path.exists() and (model_path / 'best_model.pth').exists():
            self.status_label.config(text="✓ Model Ready", style='Success.TLabel')
            return True
        else:
            self.status_label.config(text="⚠ No Model", style='Warning.TLabel')
            return False
    
    def _browse_model_dir(self):
        """Browse for model directory."""
        path = filedialog.askdirectory(title="Select Model Directory")
        if path:
            self.model_dir.set(path)
            self._check_model_status()
    
    def _browse_training_dir(self):
        """Browse for training data directory."""
        path = filedialog.askdirectory(title="Select Training Data Directory")
        if path:
            self.training_dir.set(path)
    
    def _browse_input_dir(self):
        """Browse for input directory."""
        path = filedialog.askdirectory(title="Select Input Directory")
        if path:
            self.input_dir.set(path)
    
    def _browse_output_dir(self):
        """Browse for output directory."""
        path = filedialog.askdirectory(title="Select Output Directory")
        if path:
            self.output_dir.set(path)
    
    def _browse_single_file(self):
        """Browse for single PDF file."""
        path = filedialog.askopenfilename(
            title="Select PDF File",
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")]
        )
        if path:
            self.selected_file.set(path)
    
    def _load_model(self):
        """Load the classification model."""
        model_path = Path(self.model_dir.get())
        
        if not model_path.exists():
            messagebox.showerror("Error", f"Model directory not found: {model_path}")
            return
        
        if not (model_path / 'best_model.pth').exists():
            messagebox.showerror("Error", "Model file (best_model.pth) not found")
            return
        
        try:
            from src.classifier import DocumentClassifier
            
            self.model_status.config(text="Loading model...", style='Warning.TLabel')
            self.root.update()
            
            self.classifier = DocumentClassifier(
                model_path=str(model_path),
                config_path="config.yaml",
                confidence_threshold=self.confidence_threshold.get()
            )
            
            # Load categories
            config_file = model_path / 'model_config.json'
            if config_file.exists():
                with open(config_file) as f:
                    config = json.load(f)
                categories = config.get('class_names', [])
                self.categories_label.config(text=f"Categories: {', '.join(categories)}")
            
            self.model_status.config(text="✓ Model loaded successfully", style='Success.TLabel')
            self.status_label.config(text="✓ Model Ready", style='Success.TLabel')
            
        except Exception as e:
            self.model_status.config(text=f"✗ Error: {str(e)}", style='Error.TLabel')
            messagebox.showerror("Error", f"Failed to load model: {e}")
    
    def _validate_training_data(self):
        """Validate training data folder structure."""
        path = self.training_dir.get().strip().strip('"').strip("'")
        
        if not path:
            messagebox.showwarning("Warning", "Please enter training data path")
            return
        
        try:
            from src.utils import validate_folder_structure
            
            validation = validate_folder_structure(path)
            
            if validation['valid']:
                categories_info = "\n".join([
                    f"  • {cat}: {info['pdf_count']} PDFs"
                    for cat, info in validation['categories'].items()
                ])
                self.training_data_status.config(
                    text=f"✓ Valid! {validation['total_pdfs']} PDFs in {len(validation['categories'])} categories",
                    style='Success.TLabel'
                )
                messagebox.showinfo("Valid", 
                    f"Found {validation['total_pdfs']} PDFs in {len(validation['categories'])} categories:\n\n{categories_info}")
            else:
                self.training_data_status.config(
                    text=f"✗ {validation['error']}",
                    style='Error.TLabel'
                )
                messagebox.showerror("Invalid", validation['error'])
                
        except Exception as e:
            self.training_data_status.config(text=f"✗ Error: {str(e)}", style='Error.TLabel')
    
    def _classify_single(self):
        """Classify a single document."""
        file_path = self.selected_file.get().strip()
        
        if not file_path:
            messagebox.showwarning("Warning", "Please select a PDF file")
            return
        
        if not Path(file_path).exists():
            messagebox.showerror("Error", f"File not found: {file_path}")
            return
        
        # Load model if not loaded
        if self.classifier is None:
            self._load_model()
            if self.classifier is None:
                return
        
        self.single_result_text.delete(1.0, tk.END)
        self.single_result_text.insert(tk.END, "Classifying...\n")
        self.root.update()
        
        try:
            result = self.classifier.classify(file_path)
            
            self.single_result_text.delete(1.0, tk.END)
            
            if result.get('error'):
                self.single_result_text.insert(tk.END, f"❌ Error: {result['error']}\n")
            else:
                output = []
                output.append("=" * 50)
                output.append(f"File: {result['file_name']}")
                output.append("=" * 50)
                output.append("")
                output.append(f"📁 PREDICTED CATEGORY: {result['predicted_category']}")
                output.append(f"📊 Confidence: {result['confidence']:.1%}")
                
                is_uncertain = result.get('is_uncertain', result.get('is_low_confidence', False))
                output.append(f"🔍 Status: {'⚠️ Uncertain' if is_uncertain else '✓ Certain'}")
                
                if result.get('is_out_of_domain'):
                    output.append(f"⚠️ Out of Domain: {result.get('uncertainty_reason', 'Unknown')}")
                
                output.append("")
                output.append("-" * 50)
                output.append("All Probabilities:")
                output.append("-" * 50)
                
                if result.get('all_probabilities'):
                    sorted_probs = sorted(
                        result['all_probabilities'].items(),
                        key=lambda x: -x[1] if isinstance(x[1], (int, float)) else 0
                    )
                    for cat, prob in sorted_probs:
                        if not cat.startswith('_') and isinstance(prob, (int, float)):
                            bar = "█" * int(prob * 20) + "░" * (20 - int(prob * 20))
                            output.append(f"  {cat:20} [{bar}] {prob:.1%}")
                
                self.single_result_text.insert(tk.END, "\n".join(output))
                
        except Exception as e:
            self.single_result_text.delete(1.0, tk.END)
            self.single_result_text.insert(tk.END, f"❌ Error: {str(e)}\n")
    
    def _classify_folder(self):
        """Classify all documents in a folder."""
        input_path = self.input_dir.get().strip().strip('"').strip("'")
        output_path = self.output_dir.get().strip()
        
        if not input_path:
            messagebox.showwarning("Warning", "Please enter input folder path")
            return
        
        if not Path(input_path).exists():
            messagebox.showerror("Error", f"Folder not found: {input_path}")
            return
        
        # Load model if not loaded
        if self.classifier is None:
            self._load_model()
            if self.classifier is None:
                return
        
        # Update confidence threshold
        self.classifier.confidence_threshold = self.confidence_threshold.get()
        
        # Run in thread to not block UI
        def classify_thread():
            try:
                self.folder_status.config(text="Classifying...")
                self.folder_progress['value'] = 0
                self.folder_result_text.delete(1.0, tk.END)
                
                summary = self.classifier.classify_folder(
                    input_dir=input_path,
                    output_dir=output_path if output_path else None,
                    copy_files=self.copy_files.get(),
                    generate_report=True,
                    show_progress=False
                )
                
                self.folder_progress['value'] = 100
                self.folder_status.config(text="✓ Complete")
                
                # Display results
                output = []
                output.append("=" * 50)
                output.append("CLASSIFICATION RESULTS")
                output.append("=" * 50)
                output.append("")
                output.append(f"📊 Total Documents: {summary.get('total', 0)}")
                output.append(f"✓ Classified: {summary.get('classified', 0)}")
                output.append(f"❓ Unclassified: {summary.get('unclassified', 0)}")
                output.append(f"❌ Errors: {summary.get('errors', 0)}")
                output.append("")
                output.append("-" * 50)
                output.append("Results by Category:")
                output.append("-" * 50)
                
                if summary.get('by_category'):
                    for cat, count in summary['by_category'].items():
                        if count > 0:
                            output.append(f"  {cat}: {count}")
                
                if output_path:
                    output.append("")
                    output.append(f"📁 Output saved to: {output_path}")
                
                self.folder_result_text.insert(tk.END, "\n".join(output))
                
            except Exception as e:
                self.folder_status.config(text=f"✗ Error")
                self.folder_result_text.delete(1.0, tk.END)
                self.folder_result_text.insert(tk.END, f"❌ Error: {str(e)}\n")
        
        thread = threading.Thread(target=classify_thread, daemon=True)
        thread.start()
    
    def _start_training(self):
        """Start model training."""
        data_path = self.training_dir.get().strip().strip('"').strip("'")
        
        if not data_path:
            messagebox.showwarning("Warning", "Please enter training data path")
            return
        
        if not Path(data_path).exists():
            messagebox.showerror("Error", f"Folder not found: {data_path}")
            return
        
        # Run in thread
        def train_thread():
            try:
                self.train_status.config(text="Initializing...")
                self.train_progress['value'] = 0
                self.train_log.delete(1.0, tk.END)
                
                self._log("Starting training...")
                self._log(f"Data directory: {data_path}")
                self._log(f"Epochs: {self.epochs.get()}")
                self._log(f"Batch size: {self.batch_size.get()}")
                self._log(f"Learning rate: {self.learning_rate.get()}")
                self._log("")
                
                from src.trainer import DocumentClassifierTrainer
                
                self.train_status.config(text="Preparing data...")
                self.train_progress['value'] = 10
                
                trainer = DocumentClassifierTrainer(
                    data_dir=data_path,
                    model_dir=self.model_dir.get(),
                    config_path="config.yaml"
                )
                
                trainer.epochs = self.epochs.get()
                trainer.batch_size = self.batch_size.get()
                trainer.learning_rate = self.learning_rate.get()
                trainer.early_stopping_enabled = self.early_stopping.get()
                
                self._log("Loading and preparing data...")
                trainer.prepare_data()
                self._log(f"Found {len(trainer.class_names)} categories")
                self.train_progress['value'] = 20
                
                self._log("Building model...")
                self.train_status.config(text="Building model...")
                trainer.build_model()
                self.train_progress['value'] = 30
                
                self._log("Training model (this may take a while)...")
                self.train_status.config(text="Training...")
                
                results = trainer.train()
                
                self.train_progress['value'] = 100
                self.train_status.config(text="✓ Training complete!")
                
                self._log("")
                self._log("=" * 40)
                self._log("TRAINING COMPLETE!")
                self._log("=" * 40)
                self._log(f"Best Validation Accuracy: {results['best_val_accuracy']:.2%}")
                self._log(f"Test Accuracy: {results['test_results']['accuracy']:.2%}")
                self._log(f"Test F1 Score: {results['test_results']['f1']:.2%}")
                self._log(f"Model saved to: {self.model_dir.get()}")
                
                # Reload model
                self.classifier = None
                self._check_model_status()
                
                messagebox.showinfo("Success", 
                    f"Training complete!\n\n"
                    f"Best Validation Accuracy: {results['best_val_accuracy']:.2%}\n"
                    f"Test Accuracy: {results['test_results']['accuracy']:.2%}")
                
            except Exception as e:
                self.train_status.config(text="✗ Error")
                self._log(f"\n❌ Error: {str(e)}")
                messagebox.showerror("Error", f"Training failed: {e}")
        
        thread = threading.Thread(target=train_thread, daemon=True)
        thread.start()
    
    def _log(self, message):
        """Add message to training log."""
        self.train_log.insert(tk.END, f"{message}\n")
        self.train_log.see(tk.END)
        self.root.update()


def main():
    root = tk.Tk()
    app = SmartDocClassifierApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()