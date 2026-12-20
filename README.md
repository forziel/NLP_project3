# Long-Document Summarization with Map-Reduce & Context Window Management

**NLP Project III** — Overcoming local LLM context window limitations using a hierarchical Map-Reduce summarization pipeline with Ollama and `qwen2.5:7b-instruct-q5_K_M` on the **GovReport** dataset.

- **Author:** Ali Güvenç
- **Course:** NLP — Project III

---

## 1. Overview

Local open-source LLMs running on consumer GPUs operate under tight context window limits (`num_ctx = 2048`). Naive truncation discards the majority of a long document and degrades summary quality. This project implements a **Map-Reduce summarization pipeline** in Python that:

1. Splits long documents into chunks with overlap (with a word-splitting fallback when documents lack line breaks).
2. Summarizes each chunk independently (**Map phase**).
3. Iteratively compresses and combines partial summaries (**Hierarchical Reduce phase**) so inputs never overflow `num_ctx`.
4. Evaluates outputs against human-written reference summaries using **ROUGE-1**, **ROUGE-2**, and **ROUGE-L**.

---

## 2. Reproducibility & Environment

| Parameter | Value / Configuration |
| :--- | :--- |
| **Model Name & Tag** | `qwen2.5:7b-instruct-q5_K_M` (quantization: `Q5_K_M`) |
| **Inference Engine** | Ollama `0.40.25` |
| **Hardware** | AMD Ryzen 5 5600, AMD Radeon RX 6600 (8 GB VRAM), 16 GB RAM |
| **Dataset** | `ccdv/govreport-summarization` |
| **Context Length (`num_ctx`)** | `2048` tokens (`safe_limit = 1548`) |
| **Generation Parameters** | `temperature = 0.2`, `seed = default`, `max_tokens = 200` (intermediate Reduce) |

---

## 3. Repository Contents

- `main.py` — Full Map-Reduce pipeline vs. truncated baseline evaluation on the 11,533-token report (21 chunks).
- `live_test.py` — Fast comparison script running Experiment A (`chunk_size=800`, 7 chunks) vs. Experiment B (`chunk_size=400`, 15 chunks) with ROUGE scoring.
- `technical_report.pdf` — Concise technical report (methodology, reproducibility, results, and ablation analysis).
- `README.md` — Project overview and setup instructions.

---

## 4. How to Run

### Prerequisites
1. Install [Ollama](https://ollama.com/) (`0.40.25`) and pull the model:
   ```bash
   ollama pull qwen2.5:7b-instruct-q5_K_M
   ```
2. Install required Python packages:
   ```bash
   pip install datasets rouge-score tiktoken requests
   ```

### Execution
- **Full Pipeline (Baseline vs. Map-Reduce):**
  ```bash
  python main.py
  ```
- **Live Test (Chunk Size Comparison):**
  ```bash
  python live_test.py
  ```

---

## 5. Key Results

### A. Full Report: Truncated Baseline vs. Map-Reduce (11,533 tokens, 21 chunks)

| Method | Coverage | ROUGE-1 | ROUGE-2 | ROUGE-L |
| :--- | :--- | :---: | :---: | :---: |
| Baseline (Truncated) | First 1,548 tokens (~13%) | 0.2703 | 0.0628 | 0.1252 |
| **Map-Reduce Pipeline** | **11,533 tokens (21 chunks)** | **0.4450** | **0.1338** | **0.2027** |
| **Difference (MR − Base)** | — | **+0.1747** | **+0.0710** | **+0.0775** |
| **Relative Change (%)** | — | **+64.6%** | **+113.1%** | **+61.9%** |

### B. Single-Line Ablation (`live_test.py`)
Removing the single line `combined_summaries = "\n\n".join(reduced)` inside the intermediate Reduce loop prevents compressed summaries from replacing the old text. The loop runs all 5 iterations (`max_iters = 5`) and passes overflowing summaries to the final Reduce step:

| Condition | Experiment | ROUGE-1 | ROUGE-2 | ROUGE-L |
| :--- | :--- | :---: | :---: | :---: |
| Normal Code | Exp A (`size=800`, 7 chunks) | 0.3604 | 0.0598 | 0.1504 |
| Normal Code | Exp B (`size=400`, 15 chunks) | **0.4306** | **0.1199** | **0.1770** |
| Line Removed | Exp A (`size=800`, 7 chunks) | 0.3571 | 0.0621 | 0.1476 |
| Line Removed | Exp B (`size=400`, 15 chunks) | 0.2944 | 0.0534 | 0.1218 |

With the line intact, Experiment B beats Experiment A (**+19.5%** ROUGE-1, **+100.5%** ROUGE-2, **+17.7%** ROUGE-L). Without it, Experiment B drops sharply below Experiment A (**−17.6%** ROUGE-1, **−14.0%** ROUGE-2, **−17.5%** ROUGE-L).
