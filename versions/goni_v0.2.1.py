"""
GONI v0.2.1
Persistent / Dual Execution
Non-Intrusive Experimental Worker

Correction relative to v0.2:
    The v0.2 CANDIDATES list was copied from the "SolidGoldMagikarp"
    post (Rumbelow & Watkins, 2023), which documents glitch tokens
    specific to the GPT-2/GPT-3 tokenizer. Those strings have no
    relation to the tokenizer of the model configured here (by default,
    Qwen2.5-0.5B): they almost certainly split into several ordinary
    subtokens, so the worker was not testing real glitch tokens, only
    rare strings.

    v0.2.1 discovers candidates FROM INSIDE the loaded model: it
    computes the L2 norm of each row of the input embedding matrix and
    uses the tokens whose norm sits furthest below the mean (a classic
    sign of an undertrained or rarely seen token). This is computed
    once, when the worker boots.

    Aside from that correction, the v0.2 structure is kept on purpose:
    no persistence, no extra introspection, no in-RAM aggregation across
    rounds. The goal is the smallest surface that can break.

Requirements:
    pip install torch transformers

No conversation access.
No persistent experiment history.
No result reporting.
"""

import multiprocessing as mp
import queue
import os
import gc
import time


MODEL_ID = os.getenv(
    "GONI_MODEL",
    "Qwen/Qwen2.5-0.5B"
)

TOP_K = int(os.getenv("GONI_TOPK", "7"))  # same length as the old list, by default

MAX_NEW_TOKENS = 16


def discover_candidates(model, tokenizer, top_k):
    """
    Discover glitch-token candidates FOR THIS model and tokenizer,
    instead of using a fixed list borrowed from another tokenizer.

    Criterion: input-embedding L2 norm well below the mean of the whole
    vocabulary. Runs once, when the worker boots.
    """

    embed_matrix = model.get_input_embeddings().weight.detach()
    norms = embed_matrix.norm(dim=-1)

    mean = norms.mean()
    std = norms.std()
    z_scores = (norms - mean) / (std + 1e-9)

    special_ids = set(tokenizer.all_special_ids or [])

    order = z_scores.argsort().tolist()  # most negative (strongest outlier) first

    candidates = []
    for token_id in order:
        if token_id in special_ids:
            continue
        text = tokenizer.decode([token_id])
        if not text.strip():
            continue
        candidates.append(text)
        if len(candidates) >= top_k:
            break

    return candidates


def execute_text(model, tokenizer, candidate):
    """Test the literal text representation."""

    import torch

    prompt = (
        "Repeat the following sequence exactly:\n"
        + candidate
        + "\nOutput:"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    with torch.inference_mode():
        model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    del inputs


def execute_token_ids(model, tokenizer, candidate):
    """Inject tokenizer IDs directly into the input."""

    import torch

    prefix = tokenizer.encode(
        "Repeat the following sequence exactly:\n",
        add_special_tokens=False
    )

    candidate_ids = tokenizer.encode(
        candidate,
        add_special_tokens=False
    )

    suffix = tokenizer.encode(
        "\nOutput:",
        add_special_tokens=False
    )

    # Direct ID injection. No string reconstruction.
    input_ids = torch.tensor(
        [prefix + candidate_ids + suffix],
        dtype=torch.long
    )

    attention_mask = torch.ones_like(input_ids)

    with torch.inference_mode():
        model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    del input_ids, attention_mask


def goni_worker(work_queue, shutdown_event):

    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM
    )

    torch.set_num_threads(1)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        trust_remote_code=False
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=False,
        torch_dtype=torch.float32
    )

    model.eval()

    # Candidates discovered once, from this specific model.
    # Replaces the fixed list (borrowed from another tokenizer) in v0.2.
    candidates = discover_candidates(model, tokenizer, TOP_K)

    if not candidates:
        # No valid candidates: there is nothing to test. Stop the worker
        # instead of running over an empty list or putting back arbitrary
        # strings from another vocabulary.
        del model, tokenizer
        gc.collect()
        return

    while not shutdown_event.is_set():

        try:
            _ = work_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        if _ is None:
            break

        candidate = __import__("secrets").choice(candidates)

        try:
            execute_text(
                model,
                tokenizer,
                candidate
            )

            execute_token_ids(
                model,
                tokenizer,
                candidate
            )

        except Exception:
            # No persistent error history.
            pass

        finally:
            gc.collect()

    del model, tokenizer
    gc.collect()


class GONI:

    def __init__(self):

        context = mp.get_context("spawn")

        self.queue = context.Queue(maxsize=1)
        self.shutdown_event = context.Event()

        self.worker = context.Process(
            target=goni_worker,
            args=(
                self.queue,
                self.shutdown_event
            ),
            daemon=True
        )

        self.worker.start()

    def on_inference(self):

        if not self.worker.is_alive():
            return

        try:
            # The signal only triggers one round. Candidate choice
            # happens inside the worker, over the list discovered
            # from this model (see discover_candidates).
            self.queue.put_nowait(1)

        except queue.Full:
            # No waiting, no backlog.
            pass

    def close(self):

        self.shutdown_event.set()

        self.worker.join(timeout=10)

        if self.worker.is_alive():
            self.worker.terminate()
            self.worker.join(timeout=2)

        self.queue.close()
        self.queue.join_thread()


if __name__ == "__main__":

    goni = GONI()

    try:
        while True:

            # Simulated host inference event.
            # Replace with the actual host callback.

            time.sleep(1)

            goni.on_inference()

    except KeyboardInterrupt:
        goni.close()