# Mistral + FAISS RAG Demo (Offline, Python-first)

## What this repo provides ✅
- A small RAG demo that indexes local code files (Python) and answers coding questions using a local Mistral model in GGUF/llama.cpp format.
- PowerShell setup script (`setup.ps1`) to create a conda env and install dependencies.
- `rag_demo.py`: indexer + interactive query demo (FAISS preferred, falls back to HNSWLib).

## License verification
- Mistral 7B and Mistral-7B-Instruct are released under **Apache-2.0** (per their Hugging Face model cards). That makes them OK for offline, private use subject to the license terms.

## Quick setup (high level)
1. Install Miniconda (recommended on Windows).
2. Run `setup.ps1` in PowerShell (this creates a `mistral-llm` conda env and installs packages).
3. Download a Mistral model (e.g., `mistralai/Mistral-7B-v0.1` or `Mistral-7B-Instruct`) from Hugging Face and convert to GGUF (or obtain a community GGUF quantized build). Place the GGUF file at `models/mistral/mistral-7b.gguf`.
   - See model pages: https://huggingface.co/mistralai/Mistral-7B-v0.1 and https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.1
   - Conversion hints: Many community tools (text-generation-webui, ggml conversion scripts, or `convert` utilities) can generate GGUF from HF safetensors.
4. Activate env and run:

```powershell
python rag_demo.py --model_path "models/mistral/mistral-7b.gguf" --data_dir data
```

## Notes & expectations
- With your GTX 1660 Super (6GB) it's impractical to fine-tune locally; inference should be done on CPU using GGUF builds (llama.cpp) or a very small GPU offload. The demo is built to run locally and offline.
- FAISS is recommended (fast, local). On Windows, conda-forge FAISS is the easiest to install.

## Next steps
- Run the demo to index your Python repositories (it will create a local index) and ask coding questions. After testing, we can extend to include JavaScript and add a Gradio UI.

---
If you'd like, I can now walk you through downloading a GGUF build or show the exact convert commands for Mistral weights you download (one-time online step), then you can move the resulting GGUF file to the offline machine.