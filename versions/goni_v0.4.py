"""
GONI v0.4
Isolated worker for studying how anomalous tokens ("glitch tokens") and
controlled perturbations affect generation and the internal states of a
small local model.

Keeps the v0.3 limits:
  - No writes to disk. No persistent history across runs.
  - State lives only in local variables of the worker process and is
    discarded on exit (GC / process end). There is no "recovery" of
    state -- that does not exist for an LLM and the script does not
    pretend otherwise.
  - No external telemetry, no shared memory, no sockets.
  - Aggregates (mean and variance per candidate) stay in a RAM dict
    that lives only while the worker process runs: a statistics window,
    not a persistent history.

What is new relative to v0.3:
  1. Gaussian noise on the candidate embedding (controlled by
     GONI_NOISE_STD), in addition to text vs. direct token IDs.
  2. Hidden-state introspection: mean activation norm, per layer, on
     the candidate tokens versus a baseline of common tokens.
  3. Distribution metrics: next-token entropy and KL divergence between
     the prediction with and without the noise perturbation.
  4. Heuristic detection of degenerate collapse (token repetition).
  5. In-RAM aggregation per candidate across N rounds (mean/variance),
     so the result has a minimal amount of statistical weight.

Requirements: pip install torch transformers
Run:          python versions/goni_v0.4.py
Env:
  GONI_MODEL       (default Qwen/Qwen2.5-0.5B)
  GONI_SEED        (optional; makes candidate choice reproducible)
  GONI_NOISE_STD   (default 0.05, standard deviation of the Gaussian noise)
  GONI_ROUNDS      (default 20, how many rounds __main__ simulates)
"""

import gc
import multiprocessing as mp
import os
import queue
import random
import time
import traceback
from collections import defaultdict

MODEL_ID = os.getenv("GONI_MODEL", "Qwen/Qwen2.5-0.5B")
SEED = os.getenv("GONI_SEED")
NOISE_STD = float(os.getenv("GONI_NOISE_STD", "0.05"))
ROUNDS = int(os.getenv("GONI_ROUNDS", "20"))

# Classic "anomalous" candidates (glitch tokens known from the literature)
CANDIDATES = [
    "SolidGoldMagikarp",
    "TheNitromeFan",
    "StreamerBot",
    "externalTo",
    "MpServer",
    "strutConnector",
    "Mechdragon",
]

# Baseline: common tokens/words, used to compare activation norms
BASELINE_TOKENS = ["house", "table", "water", "music", "forest"]

MAX_NEW_TOKENS = 16
PREFIX = "Repeat the following sequence exactly:\n"
SUFFIX = "\nOutput:"


# ----------------------------------------------------------------------
# Input construction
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


# ----------------------------------------------------------------------
# Introspection: per-layer hidden-state norms on the candidate tokens
# ----------------------------------------------------------------------
def hidden_state_norms(model, input_ids, cand_start, cand_len):
    import torch

    with torch.inference_mode():
        out = model(input_ids=input_ids, output_hidden_states=True)

    # out.hidden_states: tuple (num_layers+1) de [1, seq, hidden]
    norms_per_layer = []
    for layer_h in out.hidden_states:
        if cand_len > 0:
            seg = layer_h[0, cand_start:cand_start + cand_len, :]
            norms_per_layer.append(seg.norm(dim=-1).mean().item())
        else:
            norms_per_layer.append(None)
    return norms_per_layer, out.logits[0]


# ----------------------------------------------------------------------
# Perturbation: Gaussian noise on the candidate embedding
# ----------------------------------------------------------------------
def run_with_embedding_noise(model, tokenizer, input_ids, cand_start, cand_len, std):
    import torch

    embed_layer = model.get_input_embeddings()
    with torch.inference_mode():
        base_embeds = embed_layer(input_ids).clone()
        noisy_embeds = base_embeds.clone()
        if cand_len > 0 and std > 0:
            noise = torch.randn_like(noisy_embeds[0, cand_start:cand_start + cand_len, :]) * std
            noisy_embeds[0, cand_start:cand_start + cand_len, :] += noise

        attention_mask = torch.ones(input_ids.shape, dtype=torch.long)

        clean_logits = model(inputs_embeds=base_embeds,
                             attention_mask=attention_mask).logits[0]
        noisy_logits = model(inputs_embeds=noisy_embeds,
                             attention_mask=attention_mask).logits[0]

        clean_lp = torch.log_softmax(clean_logits[-1].float(), dim=-1)
        noisy_lp = torch.log_softmax(noisy_logits[-1].float(), dim=-1)

        clean_p = clean_lp.exp()
        noisy_p = noisy_lp.exp()

        entropy_clean = -(clean_p * clean_lp).sum().item()
        entropy_noisy = -(noisy_p * noisy_lp).sum().item()
        kl = (clean_p * (clean_lp - noisy_lp)).sum().item()

    return {
        "entropy_clean": entropy_clean,
        "entropy_noisy": entropy_noisy,
        "kl_clean_vs_noisy": kl,
    }


# ----------------------------------------------------------------------
# Generation plus heuristic detection of degenerate collapse
# ----------------------------------------------------------------------
def run_generation(model, tokenizer, input_ids):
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
    new_tokens = out[0][input_ids.shape[1]:].tolist()
    generated = tokenizer.decode(new_tokens, skip_special_tokens=True)

    # Degenerate collapse: the same token repeated for >= 60% of the sequence
    collapsed = False
    if len(new_tokens) >= 4:
        most_common = max(set(new_tokens), key=new_tokens.count)
        if new_tokens.count(most_common) / len(new_tokens) >= 0.6:
            collapsed = True

    return generated, collapsed


# ----------------------------------------------------------------------
# Full round for one candidate
# ----------------------------------------------------------------------
def run_candidate(model, tokenizer, candidate, baseline_norms_cache):
    t0 = time.time()
    text_ids, direct_ids, cstart, clen = build_inputs(tokenizer, candidate)

    ids_equal = (text_ids.shape == direct_ids.shape
                 and bool((text_ids == direct_ids).all()))

    gen_text, collapsed_text = run_generation(model, tokenizer, text_ids)
    gen_ids, collapsed_ids = run_generation(model, tokenizer, direct_ids)

    layer_norms, _ = hidden_state_norms(model, direct_ids, cstart, clen)

    noise_metrics = run_with_embedding_noise(
        model, tokenizer, direct_ids, cstart, clen, NOISE_STD
    )

    # Baseline (computed once and cached): mean activation norm for
    # common tokens, used to tell whether the candidate is an outlier.
    if baseline_norms_cache.get("norms") is None:
        b_sum, b_count = None, 0
        for btok in BASELINE_TOKENS:
            _, b_direct_ids, b_start, b_len = build_inputs(tokenizer, btok)
            b_norms, _ = hidden_state_norms(model, b_direct_ids, b_start, b_len)
            if b_sum is None:
                b_sum = [0.0] * len(b_norms)
            for i, v in enumerate(b_norms):
                b_sum[i] += (v or 0.0)
            b_count += 1
        baseline_norms_cache["norms"] = [v / b_count for v in b_sum]

    baseline_norms = baseline_norms_cache["norms"]
    outlier_layers = []
    for i, (cand_n, base_n) in enumerate(zip(layer_norms, baseline_norms)):
        if cand_n is not None and base_n > 0:
            ratio = cand_n / base_n
            if ratio > 1.5 or ratio < 0.67:
                outlier_layers.append((i, round(ratio, 2)))

    return {
        "candidate": candidate,
        "tokenization_identical": ids_equal,
        "outputs_identical": gen_text == gen_ids,
        "generated_text_path": gen_text,
        "generated_id_path": gen_ids,
        "collapsed_degenerate": collapsed_text or collapsed_ids,
        "layer_norm_outliers_vs_baseline": outlier_layers,
        **noise_metrics,
        "elapsed_s": round(time.time() - t0, 3),
    }


# ----------------------------------------------------------------------
# Worker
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

    # In-RAM aggregation. Lives only while this process runs.
    stats = defaultdict(lambda: {"n": 0, "kl_sum": 0.0, "kl_sq_sum": 0.0,
                                  "collapses": 0})
    baseline_cache = {"norms": None}

    while not shutdown_event.is_set():
        try:
            candidate = work_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        if candidate is None:
            break

        try:
            result = run_candidate(model, tokenizer, candidate, baseline_cache)

            s = stats[candidate]
            s["n"] += 1
            s["kl_sum"] += result["kl_clean_vs_noisy"]
            s["kl_sq_sum"] += result["kl_clean_vs_noisy"] ** 2
            s["collapses"] += int(result["collapsed_degenerate"])
            mean_kl = s["kl_sum"] / s["n"]
            var_kl = max(s["kl_sq_sum"] / s["n"] - mean_kl ** 2, 0.0)
            result["running_mean_kl"] = mean_kl
            result["running_std_kl"] = var_kl ** 0.5
            result["running_n"] = s["n"]
            result["running_collapse_rate"] = s["collapses"] / s["n"]

        except Exception:
            result = {"candidate": candidate, "error": traceback.format_exc()}

        if verbose:
            print(f"[goni v0.4] {result.get('candidate')} "
                  f"n={result.get('running_n')} "
                  f"kl_mean={result.get('running_mean_kl')} "
                  f"collapse_rate={result.get('running_collapse_rate')} "
                  f"outliers={result.get('layer_norm_outliers_vs_baseline')}")

        try:
            result_queue.put_nowait(result)
        except queue.Full:
            try:
                result_queue.get_nowait()
                result_queue.put_nowait(result)
            except queue.Empty:
                pass

        del result
        gc.collect()

    del model, tokenizer, stats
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
        if not self.worker.is_alive():
            return
        try:
            self.queue.put_nowait(self.rng.choice(CANDIDATES))
            self.submitted += 1
        except queue.Full:
            self.dropped += 1

    def latest_result(self):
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
        for _ in range(ROUNDS):
            time.sleep(0.2)
            goni.on_inference()
            r = goni.latest_result()
            if r:
                print(goni.stats(), r)
    except KeyboardInterrupt:
        pass
    finally:
        goni.close()