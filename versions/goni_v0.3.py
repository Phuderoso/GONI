"""
GONI v0.3
Isolated worker that tests how controlled input perturbations affect
sequence generation in a local model.

Scope and limits (deliberate):
  - No writes to disk. No persistent history.
  - State lives only in local variables of the worker process.
  - When the process exits, the OS and the GC discard everything.
    There is no "recovery" of state between runs -- that does not
    exist for an LLM (activations do not survive the forward pass)
    and this script does not pretend otherwise.
  - No external telemetry, no shared memory, no socket, no IPC beyond
    the queue used to send candidates to the worker.
  - Results are printed to stdout (optional) and can be read by the
    host through a return queue, only while the worker process is
    alive. Closing the process drops everything.

Requirements: pip install torch transformers
Run:          python versions/goni_v0.3.py
Env: GONI_MODEL (default Qwen/Qwen2.5-0.5B), GONI_SEED (optional)
"""

import gc
import multiprocessing as mp
import os
import queue
import random
import time
import traceback

MODEL_ID = os.getenv("GONI_MODEL", "Qwen/Qwen2.5-0.5B")
SEED = os.getenv("GONI_SEED")  # None => random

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
PREFIX = "Repeat the following sequence exactly:\n"
SUFFIX = "\nOutput:"


# ----------------------------------------------------------------------
# Input construction: text vs. direct token IDs
# ----------------------------------------------------------------------
def build_inputs(tokenizer, candidate):
    import torch

    text_ids = tokenizer(PREFIX + candidate + SUFFIX,
                         return_tensors="pt")["input_ids"]

    p = tokenizer.encode(PREFIX, add_special_tokens=False)
    c = tokenizer.encode(candidate, add_special_tokens=False)
    s = tokenizer.encode(SUFFIX, add_special_tokens=False)
    direct_ids = torch.tensor([p + c + s], dtype=torch.long)
    return text_ids, direct_ids, len(p), len(c)


def run_path(model, tokenizer, input_ids, cand_start, cand_len):
    import torch

    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        generated = tokenizer.decode(out[0][input_ids.shape[1]:],
                                     skip_special_tokens=True)

        logits = model(input_ids=input_ids,
                       attention_mask=attention_mask).logits[0]
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        nll = None
        if cand_len > 0 and cand_start > 0:
            vals = []
            for i in range(cand_start, cand_start + cand_len):
                if i < input_ids.shape[1]:
                    vals.append(-logprobs[i - 1, input_ids[0, i]].item())
            nll = sum(vals) / len(vals) if vals else None

    return {
        "n_tokens": int(input_ids.shape[1]),
        "generated": generated,
        "candidate_nll": nll,
    }


def run_candidate(model, tokenizer, candidate):
    """Run both execution paths and compare them. Nothing is persisted."""
    t0 = time.time()
    text_ids, direct_ids, cstart, clen = build_inputs(tokenizer, candidate)

    ids_equal = (text_ids.shape == direct_ids.shape
                 and bool((text_ids == direct_ids).all()))

    text_res = run_path(model, tokenizer, text_ids, cstart, clen)
    ids_res = run_path(model, tokenizer, direct_ids, cstart, clen)

    result = {
        "ts": time.time(),
        "candidate": candidate,
        "candidate_token_ids": direct_ids[0, cstart:cstart + clen].tolist(),
        "tokenization_identical": ids_equal,
        "outputs_identical": text_res["generated"] == ids_res["generated"],
        "text_path": text_res,
        "id_path": ids_res,
        "elapsed_s": round(time.time() - t0, 3),
    }

    del text_ids, direct_ids  # released explicitly; nothing survives this scope
    return result


# ----------------------------------------------------------------------
# Worker: all state is local to this function and process
# ----------------------------------------------------------------------
def goni_worker(work_queue, result_queue, shutdown_event, verbose):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, trust_remote_code=False, torch_dtype=torch.float32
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
            result = run_candidate(model, tokenizer, candidate)
        except Exception:
            result = {
                "ts": time.time(),
                "candidate": candidate,
                "error": traceback.format_exc(),
            }

        if verbose:
            print(f"[goni] {result.get('candidate')} "
                  f"tok_ident={result.get('tokenization_identical')} "
                  f"out_ident={result.get('outputs_identical')} "
                  f"nll={result.get('id_path', {}).get('candidate_nll')}")

        # Hand the result to whoever is listening RIGHT NOW.
        # If nobody reads it, it disappears -- there is no history queue.
        try:
            result_queue.put_nowait(result)
        except queue.Full:
            try:
                result_queue.get_nowait()  # drop the previous unread result
                result_queue.put_nowait(result)
            except queue.Empty:
                pass

        del result
        gc.collect()

    # End of the process lifetime: model, tokenizer, and any
    # intermediate state disappear here. Nothing can be recovered later.
    del model, tokenizer
    gc.collect()


# ----------------------------------------------------------------------
# Host
# ----------------------------------------------------------------------
class GONI:
    def __init__(self, verbose=True):
        ctx = mp.get_context("spawn")
        self.queue = ctx.Queue(maxsize=1)
        self.result_queue = ctx.Queue(maxsize=1)
        self.shutdown_event = ctx.Event()
        self.rng = random.Random(int(SEED)) if SEED is not None else random.SystemRandom()
        self.submitted = 0
        self.dropped = 0

        self.worker = ctx.Process(
            target=goni_worker,
            args=(self.queue, self.result_queue, self.shutdown_event, verbose),
            daemon=True,
        )
        self.worker.start()

    def on_inference(self):
        """Called on each host inference event. Never blocks."""
        if not self.worker.is_alive():
            return
        try:
            self.queue.put_nowait(self.rng.choice(CANDIDATES))
            self.submitted += 1
        except queue.Full:
            self.dropped += 1

    def latest_result(self):
        """Read the latest available result, if any. Does not block."""
        try:
            return self.result_queue.get_nowait()
        except queue.Empty:
            return None

    def stats(self):
        return {"submitted": self.submitted, "dropped": self.dropped}

    def close(self):
        self.shutdown_event.set()
        self.worker.join(timeout=10)
        if self.worker.is_alive():
            self.worker.terminate()
            self.worker.join(timeout=2)
        self.queue.close()
        self.queue.join_thread()
        self.result_queue.close()
        self.result_queue.join_thread()


if __name__ == "__main__":
    goni = GONI(verbose=True)
    try:
        while True:
            time.sleep(1)           # stand-in for a host inference event
            goni.on_inference()
            r = goni.latest_result()
            if r:
                print(goni.stats(), r)
    except KeyboardInterrupt:
        goni.close()