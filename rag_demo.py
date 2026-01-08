"""
Minimal RAG demo (FAISS preferred, falls back to HNSWLib)
- Indexes files in a directory
- Embeds chunks with SentenceTransformers (all-MiniLM-L6-v2)
- Stores an in-memory index (or on-disk) and answers queries with a local Mistral GGUF via llama-cpp-python

Usage:
python rag_demo.py --model_path path/to/mistral.gguf --data_dir data
"""
import argparse
import os
import glob
import numpy as np
from sentence_transformers import SentenceTransformer

try:
    import faiss
    _HAS_FAISS = True
except Exception:
    _HAS_FAISS = False
    import hnswlib

from llama_cpp import Llama

CHUNK_CHARS = 1200
EMBED_MODEL = "all-MiniLM-L6-v2"


def chunk_text(text, max_chars=CHUNK_CHARS):
    out = []
    start = 0
    while start < len(text):
        out.append(text[start:start+max_chars])
        start += max_chars
    return out


def load_files(data_dir):
    files = []
    for ext in ("**/*.py", "**/*.md", "**/*.txt"):
        files += glob.glob(os.path.join(data_dir, ext), recursive=True)
    docs = []
    for f in files:
        try:
            with open(f, 'r', encoding='utf-8') as fh:
                text = fh.read()
            chunks = chunk_text(text)
            for i, c in enumerate(chunks):
                docs.append({"id": f"{os.path.basename(f)}::{i}", "text": c, "source": f})
        except Exception as e:
            print(f"skipping {f}: {e}")
    return docs


class VectorIndex:
    def __init__(self, dim):
        self.dim = dim
        self.texts = []
        if _HAS_FAISS:
            self.index = faiss.IndexFlatL2(dim)
        else:
            self.index = hnswlib.Index(space='l2', dim=dim)
            self.index.init_index(max_elements=10000, ef_construction=200, M=16)

    def add(self, embs, texts):
        embs = np.array(embs).astype('float32')
        if _HAS_FAISS:
            self.index.add(embs)
        else:
            self.index.add_items(embs, np.arange(len(self.texts), len(self.texts)+len(texts)))
        self.texts.extend(texts)

    def query(self, emb, k=4):
        emb = np.array([emb]).astype('float32')
        if _HAS_FAISS:
            D, I = self.index.search(emb, k)
            return [(self.texts[i], float(D[0][j])) for j, i in enumerate(I[0]) if i < len(self.texts)]
        else:
            labels, distances = self.index.knn_query(emb, k=k)
            return [(self.texts[i], float(distances[0][j])) for j, i in enumerate(labels[0])]


def build_index(data_dir):
    print("Loading files...")
    docs = load_files(data_dir)
    if not docs:
        print("No docs found in data dir. Add files under the 'data' folder.")
        return None, None

    embed = SentenceTransformer(EMBED_MODEL)
    texts = [d['text'] for d in docs]
    print(f"Encoding {len(texts)} chunks with {EMBED_MODEL}...")
    embs = embed.encode(texts, show_progress_bar=True)

    idx = VectorIndex(dim=len(embs[0]))
    idx.add(embs, texts)
    return idx, docs


def build_prompt(question, contexts):
    context_text = "\n\n---\n\n".join([f"Source snippet:\n{c}" for c in contexts])
    prompt = (
        "You are a helpful coding assistant. Use the following code snippets as context to answer the user's question. "
        "If you are unsure, say you are uncertain and suggest tests or checks.\n\n"
        f"CONTEXT:\n{context_text}\n\nQUESTION: {question}\n\nAnswer:" 
    )
    return prompt


def run_loop(model_path, index):
    if not os.path.exists(model_path):
        print(f"Model path not found: {model_path}\nPlease put a GGUF model at that path.")
        return

    llm = Llama(model_path=model_path)
    print("Model loaded. Enter a question (or 'exit'):")

    while True:
        q = input('\n> ')
        if not q or q.strip().lower() in ('quit', 'exit'):
            break
        emb_model = SentenceTransformer(EMBED_MODEL)
        q_emb = emb_model.encode(q)
        hits = index.query(q_emb, k=4)
        contexts = [t for t, _ in hits]
        prompt = build_prompt(q, contexts)
        resp = llm.create_completion(prompt=prompt, max_tokens=512, temperature=0.2)
        text = resp['choices'][0]['text']
        print('\n' + text.strip())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True, help='Path to GGUF model (llama.cpp/ggml style)')
    parser.add_argument('--data_dir', default='data', help='Directory with code to index')
    args = parser.parse_args()

    idx, docs = build_index(args.data_dir)
    if idx is None:
        return

    run_loop(args.model_path, idx)


if __name__ == '__main__':
    main()
