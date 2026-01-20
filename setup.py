"""Setup script for Smart Document Classifier."""

from setuptools import setup, find_packages

setup(
    name="smart_doc_classifier",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "PyMuPDF>=1.23.0",
        "pdfplumber>=0.10.0",
        "nltk>=3.8.0",
        "gensim>=4.3.0",
        "streamlit>=1.28.0",
        "pandas>=2.0.0",
        "tqdm>=4.65.0",
        "PyYAML>=6.0",
    ],
    python_requires=">=3.9",
)
