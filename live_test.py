from main import (
    ENC,
    MODEL_NAME,
    NUM_CTX,
    count_tokens,
    evaluate_rouge,
    get_dynamic_govreport_doc,
    map_reduce_summarize,
)


def run_live_test():
  print("=" * 65)
  print("CEN471 PROJECT III - LIVE TEST")
  print("=" * 65)

  doc = get_dynamic_govreport_doc(min_tokens=8000, max_tokens=12000)
  print(f"\n[1. CONTEXT WINDOW & TOKEN INFO]")
  print(f"Model                 : {MODEL_NAME}")
  print(f"Ollama num_ctx        : {NUM_CTX} tokens (default)")
  print(f"Full Document Tokens  : {doc['token_count']} tokens")
  print(f"Overflow Ratio        : {doc['token_count'] / NUM_CTX:.2f}x larger")

  slice_tokens = ENC.encode(doc["report"])[:2400]
  test_slice = ENC.decode(slice_tokens)
  print(
      f"\nLive Test Slice       : {count_tokens(test_slice)} tokens (beginning"
      " of the full document)"
  )

  # --- EXPERIMENT A: chunk_size = 800 ---
  print("\n" + "=" * 65)
  print("EXPERIMENT A: chunk_size=800, overlap=80")
  print("=" * 65)
  res_a = map_reduce_summarize(test_slice, chunk_size=800, overlap=80)

  print("\n--- EXPERIMENT A: MAP OUTPUTS ---")
  for i, s in enumerate(res_a["map_summaries"], 1):
    print(f"\n[Map Chunk {i}]:\n{s}")

  print("\n--- EXPERIMENT A: FINAL (MASTER) SUMMARY ---")
  print(res_a["final_summary"])

  scores_a = evaluate_rouge(res_a["final_summary"], doc["summary"])
  print(f"\n>>> EXPERIMENT A ROUGE SCORES: {scores_a}")

  # --- EXPERIMENT B: Same slice, chunk_size = 400 ---
  print("\n" + "=" * 65)
  print("EXPERIMENT B: chunk_size=400, overlap=80")
  print("=" * 65)
  res_b = map_reduce_summarize(test_slice, chunk_size=400, overlap=80)

  print("\n--- EXPERIMENT B: FINAL (MASTER) SUMMARY ---")
  print(res_b["final_summary"])

  scores_b = evaluate_rouge(res_b["final_summary"], doc["summary"])
  print(f"\n>>> EXPERIMENT B ROUGE SCORES: {scores_b}")

  # --- COMPARISON TABLE ---
  n_a = len(res_a["chunks"])
  n_b = len(res_b["chunks"])
  print("\n" + "=" * 88)
  print("ROUGE COMPARISON TABLE")
  print("=" * 88)
  print(
      f"{'Experiment':<15} | {'Chunk Setting':<22} | {'ROUGE-1':>8} |"
      f" {'ROUGE-2':>8} | {'ROUGE-L':>8}"
  )
  print("-" * 88)
  print(
      f"{'Experiment A':<15} | {f'size=800 ({n_a} chunks)':<22} |"
      f" {scores_a['ROUGE-1']:>8.4f} | {scores_a['ROUGE-2']:>8.4f} |"
      f" {scores_a['ROUGE-L']:>8.4f}"
  )
  print(
      f"{'Experiment B':<15} | {f'size=400 ({n_b} chunks)':<22} |"
      f" {scores_b['ROUGE-1']:>8.4f} | {scores_b['ROUGE-2']:>8.4f} |"
      f" {scores_b['ROUGE-L']:>8.4f}"
  )
  print("-" * 88)

  d1 = scores_b["ROUGE-1"] - scores_a["ROUGE-1"]
  d2 = scores_b["ROUGE-2"] - scores_a["ROUGE-2"]
  dl = scores_b["ROUGE-L"] - scores_a["ROUGE-L"]

  print(
      f"{'Diff (B - A)':<15} | {f'+{n_b - n_a} chunks':<22} |"
      f" {d1:>+8.4f} | {d2:>+8.4f} | {dl:>+8.4f}"
  )
  print(
      f"{'Change (%)':<15} | {'—':<22} |"
      f" {(d1 / scores_a['ROUGE-1'] * 100) if scores_a['ROUGE-1'] else 0:>+7.1f}% |"
      f" {(d2 / scores_a['ROUGE-2'] * 100) if scores_a['ROUGE-2'] else 0:>+7.1f}% |"
      f" {(dl / scores_a['ROUGE-L'] * 100) if scores_a['ROUGE-L'] else 0:>+7.1f}%"
  )
  print("=" * 88)


if __name__ == "__main__":
  run_live_test()