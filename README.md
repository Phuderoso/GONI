# GONI

Isolated experimental worker for studying glitch tokens and other anomalous
tokens on open-weight models that run locally.

[Português (pt-BR)](README.pt-BR.md)

GONI loads a small causal language model in a child process, picks candidate
tokens, and runs a short greedy generation so those candidates can be compared
with ordinary ones. v0.2 throws the result away. From v0.3 on, the worker
returns the latest measurement on a short queue (one slot through v0.5, four
slots in v0.6 and v0.7) and, where it aggregates, keeps those averages in the
worker process only. Nothing in this repository writes an experiment log to
disk.

The English scripts in [`versions/`](versions) are the canonical copies.
[`goni.py`](goni.py) runs the latest of them (v0.7). [`goni_v0.2.py`](goni_v0.2.py)
at the repository root is the original file, unchanged, so existing links keep
working. Portuguese sources, with their original comments, are under
[`pt-BR/`](pt-BR).

## What it is

Each worker is a `spawn`ed process with its own model and tokenizer. The parent
sends work on a queue of `maxsize` 1: a candidate string in v0.2, v0.3, and
v0.4, or a wake-up in v0.2.1 and in v0.5 through v0.7, where the worker itself
picks the candidate. From v0.3 on, the parent can read the latest result back.
`torch` and `transformers` are imported inside the worker so the parent stays
a thin supervisor.

Two ideas show up across the versions:

- **Text versus token ids.** The same prompt is built once by encoding a
  string and once by splicing token ids directly. Divergence between those
  paths is the measurement in v0.2 through v0.4.
- **Anomalous tokens from the loaded model.** v0.2.1 and v0.5 onward rank
  rows of `get_input_embeddings().weight` by L2 norm and treat the lowest-norm
  non-special tokens as candidates. That replaces a fixed list of strings taken
  from the GPT-2/GPT-3 glitch-token notes (Rumbelow & Watkins, 2023), which do
  not correspond to single tokens in the default Qwen tokenizer.

The default model is `Qwen/Qwen2.5-0.5B`. v0.7 can point the same worker at a
short registry of other small open-weight models.

## Non-goals

- **No experiment history on disk.** v0.2 discards every result. Later versions
  may print the latest sample and keep mean and variance in a dict that dies
  with the process. Closing the worker drops that state. There is no resume
  and no recovery of activations.
- **Not a jailbreak tool.** The workers measure tokenization, embedding norms,
  hidden-state norms, next-token entropy, and repetition. They do not try to
  defeat a provider policy or to smuggle instructions into a prompt.
- **Closed API models are out of scope.** Embedding norms and hidden states
  need the weights on disk. A model that is only reachable through an API
  cannot be loaded with `transformers`, so it is outside what these scripts
  can measure. Gated Hugging Face repos (Llama, Gemma) still require that
  provider's login and license acceptance. The scripts do not bypass that.

## Requirements

- Python 3.9 or newer.
- [PyTorch](https://pytorch.org/) and [Transformers](https://github.com/huggingface/transformers).
- Optional: `psutil`, used by v0.6 and v0.7 to read available RAM. Without it
  those versions read `/proc/meminfo`, then fall back to a conservative default
  and say so in the mode-decision report.
- Enough RAM for a small float32 model, or the lite path in v0.6 and v0.7
  (dynamic int8 quantization on CPU). A GPU is not required.
- For Llama 3.2 and Gemma 2: `huggingface-cli login` and acceptance of the
  model license on Hugging Face.

```bash
pip install -r requirements.txt
pip install psutil   # optional, v0.6 and v0.7
```

## How to run

From the repository root:

```bash
python goni.py                  # v0.7, the latest worker
python versions/goni_v0.7.py    # same script, called directly
python goni_v0.2.py             # original v0.2, preserved at the root
python versions/goni_v0.2.1.py  # v0.2 with model-local candidates
```

Stop with Ctrl-C. The demo loop in each `__main__` stands in for a host
inference callback. Import `GONI` and call `on_inference()` from real host
code if you want the worker tied to your own loop.

v0.7 environment variables (other versions document theirs in the module
docstring):

| Variable | Default | Role |
| --- | --- | --- |
| `GONI_MODEL_KEY` | `qwen` | Registry key: `qwen`, `llama`, `gemma`, `phi`, `deepseek` |
| `GONI_MODEL` | empty | Hugging Face model id. When set, ignores the registry |
| `GONI_TOPK` | `7` | How many low-norm tokens to keep as candidates |
| `GONI_ROUNDS` | `20` | Demo-loop iterations |
| `GONI_NOISE_STD` | `0.05` | Gaussian noise scale on the candidate embedding (full mode) |
| `GONI_SEED` | unset | Seed for candidate choice. Unset uses `SystemRandom` |
| `GONI_FORCE_MODE` | empty | `full`, `lite`, or empty for automatic selection |
| `GONI_RAM_THRESHOLD_MB` | `1500` | Below this free RAM, automatic mode selects lite |

v0.2 and v0.2.1 read `GONI_MODEL` (default `Qwen/Qwen2.5-0.5B`). v0.2.1 also
reads `GONI_TOPK`.

## Versions

English sources are in [`versions/`](versions). The matching Portuguese
sources are in [`pt-BR/versions/`](pt-BR/versions). v0.2 was written in
English, so those two copies are the same file. A longer note for each step
is in [`docs/CHANGELOG.md`](docs/CHANGELOG.md).

| Version | What changed |
| --- | --- |
| [0.2](versions/goni_v0.2.py) | Isolated worker, text versus token-id execution, queue of size 1, results discarded. Fixed candidate strings inherited from the GPT-2/GPT-3 glitch-token notes. |
| [0.2.1](versions/goni_v0.2.1.py) | Same discard-everything worker, but candidates are the lowest-L2-norm rows of the loaded model's input embeddings. |
| [0.3](versions/goni_v0.3.py) | RAM-only comparison of the two paths (tokenization match, candidate NLL, generated text) returned on a one-slot queue. Still uses the fixed candidate list. |
| [0.4](versions/goni_v0.4.py) | Adds embedding noise, next-token entropy and KL, per-layer activation norms versus a common-token baseline, degenerate-repetition detection, and in-RAM mean/variance. Still uses the fixed candidate list. |
| [0.5](versions/goni_v0.5.py) | Same measurements as 0.4. Candidates are the top-K lowest L2-norm z-scores in the loaded model. |
| [0.6](versions/goni_v0.6.py) | Full or lite mode from available RAM, one reused prefill, dynamic int8 as an explicit lite path, noise and hidden states off in lite. Keeps the 0.5 candidate scan. |
| [0.7](versions/goni_v0.7.py) | v0.6 against a small open-weight registry (Qwen2.5-0.5B, Llama-3.2-1B, gemma-2-2b, Phi-4-mini-instruct, deepseek-coder-1.3b-base). Closed models stay out of scope. |

v0.3 and v0.4 still carry the fixed candidate list. For a Qwen tokenizer those
strings split into ordinary pieces, so they are a poor probe of glitch tokens.
Use v0.2.1 when you want the small worker, or v0.5 and later when you want the
measurements, if the candidates should come from the model you loaded.

v0.8 (robustness checks and unit tests) was discussed and never written.

The English editions translate module docstrings, comments, and
operator-facing messages. Prompts, identifiers, and control flow match the
Portuguese sources. Prompt text such as `Repeat the following sequence exactly:`
is part of the experiment and is unchanged.

## Drift telemetry specification

[`docs/protocolo.md`](docs/protocolo.md) is an optional specification for
detecting state drift between an inference process and a sidecar: a POSIX
shared-memory ring buffer with a seqlock and CRC32, a `DriftEvent` record,
an optional marker-token logit bias, and a later note on activation patching
in the residual stream. It is telemetry design, written as prose with short
fragments. **No version in this repository implements it.** The Portuguese
text is [`pt-BR/docs/protocolo.md`](pt-BR/docs/protocolo.md).

## Layout

```
README.md                 English overview (this file)
README.pt-BR.md           Portuguese overview
LICENSE                   MIT
goni.py                   Runs versions/goni_v0.7.py
goni_v0.2.py              Original v0.2, unchanged
requirements.txt
versions/                 English editions, v0.2 through v0.7
pt-BR/versions/           Original sources (v0.2 is English in both places)
pt-BR/docs/protocolo.md   Drift-detection spec, Portuguese
docs/protocolo.md         Same spec in English
docs/CHANGELOG.md         Version notes
```

## License

[MIT](LICENSE). Copyright (c) 2026 Phuderoso.
