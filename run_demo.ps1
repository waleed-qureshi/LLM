# Simple runner for the RAG demo
# Usage (PowerShell):
# conda activate mistral-llm
# .\run_demo.ps1 -ModelPath "models/mistral/mistral-7b.gguf" -DataDir "data"

param(
    [Parameter(Mandatory=$true)][string]$ModelPath,
    [string]$DataDir = "data"
)

python rag_demo.py --model_path $ModelPath --data_dir $DataDir
