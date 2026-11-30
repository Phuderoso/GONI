# Changelog

English notes for the workers in [`versions/`](../versions). The Portuguese
sources those notes were translated from are in
[`pt-BR/versions/`](../pt-BR/versions). No version here adds behavior that
was not already in its source file.

v0.8 (robustness checks and unit tests) was discussed and never written.

## 0.7

Generalizes the v0.6 worker to a registry of small open-weight models
(Qwen2.5-0.5B, Llama-3.2-1B, gemma-2-2b, Phi-4-mini-instruct,
deepseek-coder-1.3b-base). `GONI_MODEL_KEY` selects a registry entry.
`GONI_MODEL` overrides it with a Hugging Face model id. Closed models are
declared out of scope because the measurements need local weights. Every
boot decision (model, full/lite mode, fallback) is placed on the result
queue the host already reads.

## 0.6

Resource-aware full/lite worker. Full mode is float32 with generation,
hidden-state norms, and embedding noise. Lite mode uses dynamic int8
quantization on CPU, takes hidden states from the prefill forward, and
leaves noise off. The choice is made once at boot from `psutil` or
`/proc/meminfo` (or forced with `GONI_FORCE_MODE`) and is reported. A
`MemoryError` drops the worker to lite and is reported. Candidate discovery
is the same low-norm scan as v0.5.

## 0.5

Same measurements as v0.4, with the candidate list fixed. The worker scans
`get_input_embeddings().weight`, computes an L2-norm z-score per token, and
uses the `GONI_TOPK` most anomalous (lowest-norm) non-special tokens as
candidates discovered from the loaded model.

## 0.4

Glitch-token experiment on top of the v0.3 worker: Gaussian noise on the
candidate embedding, next-token entropy and KL divergence, per-layer
activation norms against a common-token baseline, a heuristic for degenerate
repetition, and mean/variance aggregation kept in RAM for the life of the
process. Still uses the fixed candidate list from v0.2.

## 0.3

Isolated RAM-only worker. No disk, no history, no shared memory. Compares
the text path with the direct token-id path (whether tokenization matches,
candidate NLL, generated text) and returns the latest result on a queue of
`maxsize` 1. Still uses the fixed candidate list from v0.2. That list is the
flaw corrected in v0.2.1 and again in v0.5.

## 0.2.1

Minimal correction of v0.2. Candidates are the lowest-L2-norm rows of the
loaded model's input embedding matrix, computed once at worker boot, instead
of the fixed strings inherited from the GPT-2/GPT-3 glitch-token notes.
Persistence, extra introspection, and cross-round aggregation stay out.

## 0.2

Original worker shipped at the repository root and copied to
`versions/goni_v0.2.py`. Persistent isolated process, dual execution (literal
text versus direct token ids), queue of `maxsize` 1, results discarded, no
shared context with the host conversation, no result history. Default model
`Qwen/Qwen2.5-0.5B`. Candidate strings are a fixed list, chosen with
`secrets.choice`. This file was written in English. There is no separate
Portuguese edition.

## Unreleased specification

[`docs/protocolo.md`](protocolo.md) is a drift-detection specification
(POSIX shared-memory ring buffer, optional marker-token logit bias, optional
activation-patching note). It is not implemented by any script in this
repository.
