from datasets import load_dataset
import ollama
from rouge_score import rouge_scorer
import tiktoken

# --- CONFIGURATION ---
MODEL_NAME = "qwen2.5:7b-instruct-q5_K_M"
NUM_CTX = 2048  # Ollama default context window
ENC = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
  return len(ENC.encode(text))


def get_dynamic_govreport_doc(min_tokens=8000, max_tokens=12000, split="test"):
  """Streams a single appropriately sized report without saving the dataset to disk."""
  print(f"Connecting to '{split}' split (streaming=True)...")
  dataset = load_dataset(
      "ccdv/govreport-summarization", split=split, streaming=True
  )

  for idx, row in enumerate(dataset):
    doc_text = row["report"]
    summary_text = row["summary"]
    token_count = count_tokens(doc_text)

    if min_tokens <= token_count <= max_tokens:
      print(f"Report found! (Index: {idx}, Total Tokens: {token_count})")
      return {
          "index": idx,
          "token_count": token_count,
          "report": doc_text,
          "summary": summary_text,
      }

  raise ValueError(
      f"No report found in the {min_tokens}-{max_tokens} token range."
  )


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 100) -> list:
  paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
  chunks = []
  current_chunk = []
  current_tokens = 0

  for para in paragraphs:
    para_tokens = count_tokens(para)

    if para_tokens > chunk_size:
      if current_chunk:
        chunks.append("\n\n".join(current_chunk))
        current_chunk = []
        current_tokens = 0

      words = para.split()
      temp_words = []
      temp_tokens = 0
      for w in words:
        w_tok = count_tokens(w + " ")
        if temp_tokens + w_tok > chunk_size and temp_words:
          chunks.append(" ".join(temp_words))
          overlap_words = (
              temp_words[-int(overlap / 1.5) :] if overlap > 0 else []
          )
          temp_words = overlap_words + [w]
          temp_tokens = count_tokens(" ".join(temp_words))
        else:
          temp_words.append(w)
          temp_tokens += w_tok
      if temp_words:
        chunks.append(" ".join(temp_words))
      continue

    if current_tokens + para_tokens > chunk_size and current_chunk:
      chunks.append("\n\n".join(current_chunk))
      if overlap > 0 and count_tokens(current_chunk[-1]) <= overlap:
        current_chunk = [current_chunk[-1], para]
        current_tokens = count_tokens(current_chunk[0]) + para_tokens
      else:
        current_chunk = [para]
        current_tokens = para_tokens
    else:
      current_chunk.append(para)
      current_tokens += para_tokens

  if current_chunk:
    chunks.append("\n\n".join(current_chunk))

  return chunks


def call_llm(prompt: str, system_msg: str = "", max_tokens: int = 250) -> str:
  messages = []
  if system_msg:
    messages.append({"role": "system", "content": system_msg})
  messages.append({"role": "user", "content": prompt})

  response = ollama.chat(
      model=MODEL_NAME,
      messages=messages,
      options={
          "num_ctx": NUM_CTX,
          "temperature": 0.2,
          "num_predict": max_tokens,
      },
  )
  return response["message"]["content"].strip()


def map_reduce_summarize(text: str, chunk_size: int = 1200, overlap: int = 100):
  """Runs the Map-Reduce pipeline; returns chunks, intermediate Map summaries, and final summary."""
  chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
  map_summaries = []

  print(f"\n[MAP PHASE] Processing {len(chunks)} chunks...")
  for i, chunk in enumerate(chunks, 1):
    prompt = (
        "Summarize the following section of a government report clearly and"
        " concisely. Keep key facts, numbers, entities, and"
        f" findings:\n\n{chunk}"
    )
    summary = call_llm(
        prompt,
        system_msg="You are an expert technical and policy summarizer.",
        max_tokens=200,
    )
    map_summaries.append(summary)
    print(
        f"  -> Chunk {i}/{len(chunks)} summarized"
        f" ({count_tokens(chunk)} tokens -> {count_tokens(summary)} tokens)."
    )

  print(
      "\n[REDUCE PHASE] Combining intermediate summaries into a master summary..."
  )
  combined_summaries = "\n\n".join(
      [f"Section {i+1}: {s}" for i, s in enumerate(map_summaries)]
  )

  # (safe_limit=1548)
  safe_limit = NUM_CTX - 500
  max_iters = 5
  iters = 0

  while count_tokens(combined_summaries) > safe_limit and iters < max_iters:
    iters += 1
    print(
        "  -> Intermediate summaries near num_ctx limit"
        f" ({count_tokens(combined_summaries)} tokens), running intermediate"
        f" Reduce ({iters})..."
    )
    sub_chunks = chunk_text(
        combined_summaries, chunk_size=safe_limit // 2, overlap=0
    )
    reduced = []
    for sc in sub_chunks:
      p = (
          "Condense these partial summaries into a single short paragraph (max"
          " 150 words), keeping only the most essential findings and"
          f" numbers:\n\n{sc}"
      )
      reduced.append(call_llm(p, max_tokens=200))
    combined_summaries = "\n\n".join(reduced) 

  reduce_prompt = (
      "Below are summaries of consecutive sections of a long government"
      " report. Synthesize them into a single, coherent, well-structured master"
      " summary covering the beginning, middle, and key conclusions of the"
      f" report:\n\n{combined_summaries}"
  )
  final_summary = call_llm(
      reduce_prompt,
      system_msg="You are an expert technical and policy summarizer.",
      max_tokens=400,
  )

  return {
      "chunks": chunks,
      "map_summaries": map_summaries,
      "final_summary": final_summary,
  }


def run_baseline(text: str) -> str:
  max_input_tokens = NUM_CTX - 500 # (~1548 tokens)
  tokens = ENC.encode(text)[:max_input_tokens]
  truncated_text = ENC.decode(tokens)

  prompt = (
      "Summarize the following government report clearly and concisely:\n\n"
      f"{truncated_text}"
  )
  return call_llm(
      prompt,
      system_msg="You are an expert technical and policy summarizer.",
      max_tokens=300,
  )


def evaluate_rouge(generated_summary: str, reference_summary: str) -> dict:
  scorer = rouge_scorer.RougeScorer(
      ["rouge1", "rouge2", "rougeL"], use_stemmer=True
  )
  scores = scorer.score(reference_summary, generated_summary)
  return {
      "ROUGE-1": round(scores["rouge1"].fmeasure, 4),
      "ROUGE-2": round(scores["rouge2"].fmeasure, 4),
      "ROUGE-L": round(scores["rougeL"].fmeasure, 4),
  }


if __name__ == "__main__":
  print("=== FULL DOCUMENT COMPARISON FOR REPORT (BASELINE vs MAP-REDUCE) ===")
  doc = get_dynamic_govreport_doc(min_tokens=8000, max_tokens=12000)

  print(f"\nModel: {MODEL_NAME}")
  print(f"num_ctx: {NUM_CTX}")
  print(f"Full Document Tokens: {doc['token_count']}")

  # 1. Baseline
  print("\n--- 1. BASELINE (Truncated Beginning) ---")
  baseline_summary = run_baseline(doc["report"])
  baseline_scores = evaluate_rouge(baseline_summary, doc["summary"])
  print(f"Baseline ROUGE Scores: {baseline_scores}")

  # 2. Map-Reduce
  print("\n--- 2. MAP-REDUCE (Full Document) ---")
  mr_result = map_reduce_summarize(doc["report"], chunk_size=1200, overlap=100)
  mr_scores = evaluate_rouge(mr_result["final_summary"], doc["summary"])
  print(f"Map-Reduce ROUGE Scores: {mr_scores}")

  # --- 3. COMPARISON TABLE ---
  print("\n" + "=" * 88)
  print("BASELINE vs MAP-REDUCE ROUGE COMPARISON TABLE")
  print("=" * 88)
  print(
      f"{'Method':<20} | {'Coverage':<24} | {'ROUGE-1':>8} | {'ROUGE-2':>8} |"
      f" {'ROUGE-L':>8}"
  )
  print("-" * 88)
  base_scope = f"First {NUM_CTX - 500} tokens"
  mr_scope = f"{doc['token_count']} tokens ({len(mr_result['chunks'])} chunks)"
  print(
      f"{'Baseline':<20} | {base_scope:<24} |"
      f" {baseline_scores['ROUGE-1']:>8.4f} |"
      f" {baseline_scores['ROUGE-2']:>8.4f} |"
      f" {baseline_scores['ROUGE-L']:>8.4f}"
  )
  print(
      f"{'Map-Reduce':<20} | {mr_scope:<24} |"
      f" {mr_scores['ROUGE-1']:>8.4f} |"
      f" {mr_scores['ROUGE-2']:>8.4f} |"
      f" {mr_scores['ROUGE-L']:>8.4f}"
  )
  print("-" * 88)

  d1 = mr_scores["ROUGE-1"] - baseline_scores["ROUGE-1"]
  d2 = mr_scores["ROUGE-2"] - baseline_scores["ROUGE-2"]
  dl = mr_scores["ROUGE-L"] - baseline_scores["ROUGE-L"]

  print(
      f"{'Diff (MR - Base)':<20} | {'—':<24} |"
      f" {d1:>+8.4f} | {d2:>+8.4f} | {dl:>+8.4f}"
  )
  print(
      f"{'Change (%)':<20} | {'—':<24} |"
      f" {(d1 / baseline_scores['ROUGE-1'] * 100) if baseline_scores['ROUGE-1'] else 0:>+7.1f}% |"
      f" {(d2 / baseline_scores['ROUGE-2'] * 100) if baseline_scores['ROUGE-2'] else 0:>+7.1f}% |"
      f" {(dl / baseline_scores['ROUGE-L'] * 100) if baseline_scores['ROUGE-L'] else 0:>+7.1f}%"
  )
  print("=" * 88)