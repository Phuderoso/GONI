GONI v0.2

Persistent worker process. Dual execution (text representation and direct token IDs). Queue maxsize 1. Results discarded. No shared context with primary inference. No result history.

Requirements:
    pip install torch transformers

Run:
    python goni_v0.2.py

Model configurable via GONI_MODEL environment variable. Default: Qwen/Qwen2.5-0.5B.

The selection of candidates is currently random (secrets.choice). The queue discards when full.
