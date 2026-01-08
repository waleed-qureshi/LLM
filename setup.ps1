# PowerShell setup script for Mistral RAG demo (Windows)
# Requirements: Miniconda (recommended) or Python 3.10+ and pip
# Usage: Run in an elevated PowerShell or regular PowerShell after installing Miniconda

# 1) Create conda env (recommended for FAISS on Windows)
conda create -y -n mistral-llm python=3.10
conda activate mistral-llm

# 2) Install FAISS via conda-forge (fast, recommended)
conda install -y -c conda-forge faiss-cpu

# 3) Install Python packages
pip install --upgrade pip
pip install llama-cpp-python sentence-transformers hnswlib gradio

# NOTE: If you prefer not to use conda, create a venv and install the pip packages.
# FAISS on Windows via pip can be difficult; if you don't use conda the demo will fall back to hnswlib for vector search.

Write-Host "Setup complete. Activate the 'mistral-llm' conda env before running the demo."
