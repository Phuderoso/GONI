"""
GONI v0.2
Persistent / Dual Execution
Non-Intrusive Experimental Worker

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

CANDIDATES = [
    "SolidGoldMagikarp",
    "TheNitromeFan",
    "StreamerBot",
    "externalTo",
    "MpServer",
    "strutConnector",
    "Mechdragon",
]

MAX_NEW_TOKENS = 16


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

    while not shutdown_event.is_set():

        try:
            candidate = work_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        if candidate is None:
            break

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
            candidate = __import__("secrets").choice(
                CANDIDATES
            )

            self.queue.put_nowait(candidate)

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
