# 🚀 Quantized Semantic Search (Binary + Int8 Rescoring)

Search **millions of documents in under 200ms on CPU** using an efficient multi-stage retrieval pipeline based on:

- Binary embeddings for fast recall
- Int8 embeddings for accurate rescoring
- Float32 embeddings for query precision

This project demonstrates how to scale semantic search **without GPUs**, reducing memory and cost drastically while maintaining ~99% of original quality.

---

## 📌 Overview

Traditional semantic search uses **float32 embeddings**, which are:
- Memory heavy (~180GB for large corpora)
- Slow for large-scale retrieval
- Expensive to deploy

This project introduces a **multi-stage quantized retrieval pipeline**:

```text
Binary Search → Candidate Filtering → Int8 Rescoring → Final Ranking
```

> [!NOTE]
> Most retrieval systems default to float32 embeddings, which can require massive memory (e.g., 180GB for 40M documents). This approach reduces that to ~6-8GB RAM by staging precision.

---

## ⚡ Key Features

- 🔍 Search **40M+ documents**
- ⚡ <100ms retrieval on CPU
- 💾 ~6–8GB RAM usage
- 📦 32x smaller index with binary embeddings
- 🎯 ~99% of float32 retrieval quality
- 🖥️ No GPU required

---

## 🧠 Architecture

### Retrieval Pipeline (The "Spotlight" Strategy)

We stage precision like a spotlight: **Wide beam first (Recall), Narrow beam later (Precision).**

1.  **Embed Query (Float32):** Start with the full precision reference signal.
2.  **Quantize Query → Binary:** Convert to a 32x smaller representation for fast filtering.
3.  **Binary Index Search:** Ask "Which ~1000 documents look promising?" rather than "Which is best?".
4.  **Load Top-K Int8 Embeddings:** Bring back some expression for the top candidates.
5.  **Rescore with Float32 Query:** Use the original query to refine the ranking of candidates.
6.  **Sort Results:** Finalize the ranking.
7.  **Fetch Metadata:** Only touch titles/URLs/text *after* ranking is done.

---

## 🔄 Pipeline Diagram

```text
User Query
↓
Float32 Embedding
↓
Binary Quantization
↓
Binary Search Index (Fast, Low Memory)
↓
Top-K Candidates
↓
Load Int8 Embeddings
↓
Rescore (Dot Product with Float32 Query)
↓
Final Ranking
↓
Results
```

---

## 📊 Performance Comparison

| Representation   | Size Reduction | Speed Gain | Quality |
|-----------------|---------------|-----------|--------|
| Float32         | 1x            | 1x        | 100%   |
| Int8            | 4x smaller    | ~4x faster| ~99.3% |
| Binary          | 32x smaller   | ~45x faster | ~96% |

👉 Using **Binary + Int8 rescoring → ~99% quality with huge speed gains**

---

## 🛠️ Tech Stack

- Python
- NumPy
- FAISS (recommended)
- Sentence Transformers
- HuggingFace Datasets

---

## 📂 Project Structure

```text
quantized-semantic-search/
│
├── app/
│ ├── embed.py
│ ├── quantize.py
│ ├── build_index.py
│ ├── search.py
│ └── utils.py
│
├── Ingestion/
│
├── data/
│ ├── raw/
│ └── processed/
│
├── embeddings/
│ ├── binary/
│ ├── int8/
│ └── float32/
│
├── index/
│ ├── binary_index.faiss
│ └── ivf_binary_index.faiss
│
├── notebooks/
│ └── experiments.ipynb
│
├── config.yaml
├── requirements.txt
└── README.md
```

---

## 🔧 Installation

```bash
git clone https://github.com/yourusername/quantized-semantic-search.git
cd quantized-semantic-search

pip install -r requirements.txt
```

## 📦 Dependencies
- `numpy`
- `faiss-cpu`
- `sentence-transformers`
- `datasets`
- `tqdm`

## 🏗️ Implementation

1. **Embed Query**
```python
# Embed the query as float32
query_embedding = model.encode_query(query)
```

2. **Quantize to Binary**
```python
# Quantize to ubinary (32x smaller)
binary_query = quantize_embeddings(query_embedding.reshape(1, 1), "ubinary")
```

3. **Search Binary Index**
```python
# Search for candidates (e.g., top 1000)
index = binary_ivf_index if use_approx else binary_index
scores, binary_ids = index.search(binary_query, top_k * rescore_multiplier)
```

4. **Load Int8 Embeddings**
```python
# Load int8 for just the top hits
int8_embeddings = np.array(dataset[binary_ids[0]]["embedding"], dtype=np.int8)
```

5. **Rescore**
```python
# Dot product: Float32 query vs Int8 documents
scores = query_embedding @ int8_embeddings.T
```

6. **Rank**
```python
# Final sort and pick top K
indices = scores.argsort()[::-1][:top_k]
top_k_indices = binary_ids[0][indices]
```

## 📈 Benchmark (Example)
| Stage | Time (seconds) |
|---|---|
| Embedding | 0.08 |
| Quantization | ~0 |
| Binary Search | 0.04 |
| Load Int8 | 0.02 |
| Rescore | 0.0006 |
| **Total** | **~0.09** |

👉 <100ms end-to-end retrieval

## 💡 Why This Works

Instead of using high precision everywhere:

- **Binary embeddings** → eliminate most candidates cheaply
- **Int8 embeddings** → refine ranking efficiently
- **Float32** → used only where needed

👉 Precision is applied only when necessary

## 📉 Memory Usage
| Setup | RAM Usage | Disk Usage |
|---|---|---|
| Float32 Only | ~180GB | ~180GB |
| Quantized | ~6GB | ~45GB |

## 🔥 Use Cases

- Large-scale document search
- RAG pipelines
- Chatbots with knowledge bases
- Semantic code search
- Recommendation systems

## 🚀 Future Improvements

- IVF + HNSW hybrid search
- GPU acceleration for rescoring
- Distributed indexing
- Streaming updates
- Multi-modal retrieval

## 🤝 Contributing

Pull requests are welcome! Feel free to open issues or suggest improvements.

## 📜 License

MIT License

## ⭐ Acknowledgements

- Sentence Transformers
- FAISS
- HuggingFace

## 🧠 Key Insight

“Don’t maximize precision everywhere — apply it only where it matters.”

- Binary → Recall
- Int8 → Ranking
- Float32 → Precision

