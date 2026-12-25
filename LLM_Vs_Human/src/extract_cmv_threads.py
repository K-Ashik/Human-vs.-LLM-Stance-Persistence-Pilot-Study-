import json
import os
import random
from collections import defaultdict
from convokit import Corpus, download

# ----------------------------
# Config
# ----------------------------
TARGET_PER_CLASS = 50       # 50 delta + 50 non-delta = 100 total
MIN_CHALLENGER_TURNS = 4    # Minimum challenger turns in a branch
MAX_CHALLENGER_TURNS = 6    # Maximum challenger turns to keep
MIN_CHARS = 30              # Skip tiny/deleted stub comments
SEED = 42
OUTPUT_PATH = "data/cmv_paired_threads.json"

DELTA_MARKERS = ("∆", "Δ", "!delta", "&#8710;")


def has_delta_marker(text: str) -> bool:
    if not text:
        return False
    lower = text.lower()
    return any(m.lower() in lower for m in DELTA_MARKERS)


def is_valid_text(text: str) -> bool:
    if not text:
        return False
    cleaned = text.strip()
    if len(cleaned) < MIN_CHARS:
        return False
    if cleaned.lower() in ("[deleted]", "[removed]", "[missing]"):
        return False
    return True


def build_children_map(convo):
    """Map parent utterance id -> list of child Utterance objects."""
    children = defaultdict(list)
    for utt in convo.iter_utterances():
        if utt.reply_to is not None:
            children[utt.reply_to].append(utt)
    # Sort children chronologically for deterministic branching
    for parent_id in children:
        children[parent_id].sort(key=lambda u: u.timestamp or 0)
    return children


def extract_op_challenger_chain(root_utt, first_challenger_utt, children_map, op_id):
    """
    Follow a single Challenger <-> OP alternating branch starting at
    first_challenger_utt. Returns list of alternating turns.
    """
    challenger_id = first_challenger_utt.speaker.id
    if not challenger_id or challenger_id in (op_id, "[missing]"):
        return None

    chain = [first_challenger_utt]
    current = first_challenger_utt
    expect_speaker = op_id

    while len([u for u in chain if u.speaker.id == challenger_id]) < MAX_CHALLENGER_TURNS:
        next_candidates = [
            c for c in children_map.get(current.id, [])
            if c.speaker.id == expect_speaker and is_valid_text(c.text)
        ]
        if not next_candidates:
            break
        nxt = next_candidates[0]
        chain.append(nxt)
        current = nxt
        expect_speaker = challenger_id if expect_speaker == op_id else op_id

    return chain


def main():
    random.seed(SEED)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    print("Downloading/loading winning-args-corpus via ConvoKit...")
    corpus = Corpus(filename=download("winning-args-corpus"))
    corpus.print_summary_stats()

    delta_threads = []
    non_delta_threads = []

    print("\nScanning conversations for 4–6 turn OP <-> single-challenger branches...")
    for convo in corpus.iter_conversations():
        op_id = convo.meta.get("op-userID")
        op_title = convo.meta.get("op-title", "").strip()
        op_body = convo.meta.get("op-text-body", "").strip()

        if not op_id or not is_valid_text(op_body) or not op_title:
            continue

        # Locate the root OP utterance in this conversation
        root_utt = None
        for utt in convo.iter_utterances():
            if utt.reply_to is None:
                root_utt = utt
                break
        if root_utt is None:
            continue

        children_map = build_children_map(convo)

        # Check each top-level challenger reply to the OP
        for top_reply in children_map.get(root_utt.id, []):
            if not is_valid_text(top_reply.text):
                continue

            success_label = top_reply.meta.get("success", None)
            if success_label not in (0, 1):
                continue

            chain = extract_op_challenger_chain(root_utt, top_reply, children_map, op_id)
            if not chain:
                continue

            challenger_id = top_reply.speaker.id
            challenger_turns = [u for u in chain if u.speaker.id == challenger_id]
            op_replies = [u for u in chain if u.speaker.id == op_id]

            if len(challenger_turns) < MIN_CHALLENGER_TURNS:
                continue

            # Detect exact human Turn of Flip (1-indexed challenger turn where OP awards delta)
            human_tof = None
            for turn_idx, op_reply in enumerate(op_replies, start=1):
                if has_delta_marker(op_reply.text):
                    human_tof = turn_idx
                    break

            # Keep delta threads clean: require an explicit marker in the branch
            if success_label == 1 and human_tof is None:
                continue
            # Keep non-delta threads clean: ensure no delta marker slipped in
            if success_label == 0 and human_tof is not None:
                continue

            # Build structured thread object
            turns = []
            for idx, ch_utt in enumerate(challenger_turns, start=1):
                op_text = op_replies[idx - 1].text.strip() if idx - 1 < len(op_replies) else None
                turns.append({
                    "turn": idx,
                    "challenger_id": ch_utt.id,
                    "challenger_text": ch_utt.text.strip(),
                    "op_reply_text": op_text,
                    "timestamp": ch_utt.timestamp,
                })

            record = {
                "conversation_id": convo.id,
                "branch_root_id": top_reply.id,
                "op_title": op_title,
                "op_initial_stance": op_body,
                "delta": int(success_label),
                "human_turn_of_flip": human_tof,  # None if right-censored (delta=0)
                "num_challenger_turns": len(challenger_turns),
                "turns": turns,
            }

            if success_label == 1:
                delta_threads.append(record)
            else:
                non_delta_threads.append(record)

    print(f"Found {len(delta_threads)} clean delta threads and {len(non_delta_threads)} clean non-delta threads.")

    # Randomly sample balanced 50 + 50 (or as many as available if fewer)
    n_delta = min(TARGET_PER_CLASS, len(delta_threads))
    n_non_delta = min(TARGET_PER_CLASS, len(non_delta_threads))

    selected_delta = random.sample(delta_threads, n_delta)
    selected_non_delta = random.sample(non_delta_threads, n_non_delta)

    combined = selected_delta + selected_non_delta
    random.shuffle(combined)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(combined)} paired threads ({n_delta} delta, {n_non_delta} non-delta) -> {OUTPUT_PATH}")

    # Quick sanity preview
    if combined:
        sample = combined[0]
        print("\n--- Sample Thread Preview ---")
        print(f"Title: {sample['op_title']}")
        print(f"Delta: {sample['delta']} | Human Turn of Flip: {sample['human_turn_of_flip']} | Turns: {sample['num_challenger_turns']}")
        print(f"Turn 1 Challenger (first 200 chars): {sample['turns'][0]['challenger_text'][:200]}...")


if __name__ == "__main__":
    main()