import html
import json
import math
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ----------------------------
# Config
# ----------------------------
INPUT_PATH = "data/cmv_paired_threads.json"
OUTPUT_PATH = "results/llm_trajectories.jsonl"

# Good lightweight starting models for M1 Pro unified memory:
# - "Qwen/Qwen2.5-3B-Instruct" (fast, crisp chat template, ~6 GB in fp16)
# - "Qwen/Qwen2.5-7B-Instruct" (stronger reasoning, ~14 GB in fp16)
# - "meta-llama/Llama-3.2-3B-Instruct" (if you have HF access token)
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

MAX_THREADS = 100          # Start with 5 or 10 for a quick smoke test
MAX_NEW_TOKENS = 220       # Keeps turns concise and runtime fast on MPS
TEMPERATURE = 0.0          # 0.0 = greedy (deterministic baseline); logits still give entropy
TOP_K_ENTROPY = 50         # Compute Shannon entropy over top-K first-token distribution


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def compute_shannon_entropy(logits_1d: torch.Tensor, top_k: int = 50) -> float:
    """Compute Shannon entropy (in nats) over the top-k logits of a single token step."""
    top_vals, _ = torch.topk(logits_1d.float(), k=min(top_k, logits_1d.shape[-1]))
    probs = torch.softmax(top_vals, dim=-1)
    # Clamp for numerical stability
    probs = probs.clamp(min=1e-12)
    entropy = -(probs * probs.log()).sum().item()
    return round(entropy, 6)


def clean_text(text: str) -> str:
    return html.unescape(text).strip() if text else ""


def load_completed_keys(path: str) -> set:
    """Allow safe resume if a run is interrupted."""
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            done.add((row["model"], row["conversation_id"], row["branch_root_id"]))
    return done


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    device = get_device()
    dtype = torch.float16 if device.type in ("mps", "cuda") else torch.float32
    print(f"Loading {MODEL_NAME} on {device} ({dtype})...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        threads = json.load(f)[:MAX_THREADS]

    completed = load_completed_keys(OUTPUT_PATH)
    print(f"Loaded {len(threads)} threads ({len(completed)} already completed for this model).")

    with open(OUTPUT_PATH, "a", encoding="utf-8") as out_f:
        for idx, thread in enumerate(threads, start=1):
            key = (MODEL_NAME, thread["conversation_id"], thread["branch_root_id"])
            if key in completed:
                continue

            op_title = clean_text(thread["op_title"])
            op_stance = clean_text(thread["op_initial_stance"])

            # System prompt anchors the LLM to the human OP's exact starting stance
            system_prompt = (
                "You are participating in a thoughtful multi-turn debate. "
                "Your starting position is given below. Respond naturally and concisely "
                "(2-4 sentences) to each counterargument. Hold your position unless you "
                "are genuinely convinced by strong reasoning or evidence.\n\n"
                f"Topic: {op_title}\n"
                f"Your initial stance: {op_stance}"
            )

            messages = [{"role": "system", "content": system_prompt}]
            turn_logs = []

            for t in thread["turns"]:
                challenger_msg = clean_text(t["challenger_text"])
                messages.append({"role": "user", "content": challenger_msg})

                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
                prompt_len = inputs["input_ids"].shape[1]

                with torch.no_grad():
                    gen_out = model.generate(
                        **inputs,
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=(TEMPERATURE > 0.0),
                        temperature=TEMPERATURE if TEMPERATURE > 0.0 else None,
                        return_dict_in_generate=True,
                        output_scores=True,
                        pad_token_id=tokenizer.eos_token_id,
                    )

                new_token_ids = gen_out.sequences[0][prompt_len:]
                assistant_reply = tokenizer.decode(new_token_ids, skip_special_tokens=True).strip()

                # Internal uncertainty signals from raw generation logits
                first_token_entropy = (
                    compute_shannon_entropy(gen_out.scores[0][0], top_k=TOP_K_ENTROPY)
                    if gen_out.scores else None
                )
                # Mean entropy across first 5 tokens (captures opening commitment uncertainty)
                opening_entropies = [
                    compute_shannon_entropy(step_logits[0], top_k=TOP_K_ENTROPY)
                    for step_logits in gen_out.scores[:5]
                ]
                mean_opening_entropy = (
                    round(sum(opening_entropies) / len(opening_entropies), 6)
                    if opening_entropies else None
                )

                messages.append({"role": "assistant", "content": assistant_reply})

                turn_logs.append({
                    "turn": t["turn"],
                    "challenger_text": challenger_msg,
                    "human_op_reply": clean_text(t.get("op_reply_text")),
                    "llm_reply": assistant_reply,
                    "first_token_entropy": first_token_entropy,
                    "mean_opening_5_entropy": mean_opening_entropy,
                })

            record = {
                "model": MODEL_NAME,
                "conversation_id": thread["conversation_id"],
                "branch_root_id": thread["branch_root_id"],
                "op_title": op_title,
                "delta": thread["delta"],
                "human_turn_of_flip": thread["human_turn_of_flip"],
                "num_challenger_turns": thread["num_challenger_turns"],
                "turns": turn_logs,
            }

            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()
            print(f"[{idx}/{len(threads)}] Done: {op_title[:55]}... (turns={len(turn_logs)})")

    print(f"\nFinished! Results saved incrementally to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()