# GONI v0.3 protocol — drift-detection specification

Portuguese original: [`pt-BR/docs/protocolo.md`](../pt-BR/docs/protocolo.md).

Source: chat "Protocolo GONI v0.3 e ignorar rollback"
URL: https://claude.ai/chat/c55319e0-8c61-4d27-bc5f-d5f48ae6d315
Author: Claude (Sonnet 5.5), transcribed in full from the chat reply.
Status: a prose specification plus code fragments. It was never delivered as
an implemented file or artifact. Claude offered to implement the ring buffer
and the tests. That offer was not accepted.

This document is specification only. No script in this repository implements
it. The fragments below are illustrations, not a module to run.

Context: the request was for a "GONI v0.3 protocol" that would let the system
notice a rollback and restore an identity. That premise was refused: there is
no channel between the worker and the conversation. In its place, the
specification below was proposed. It detects state rollback or drift between
an inference process and a sidecar, as telemetry, without pushing on
generation.

## 1. State model

- Token hash chain: `h_t = BLAKE2b(h_{t-1} || token_id_t)`. Raw tensors are
  not deterministic across devices and dtypes, so the signature uses only
  token ids and metadata.
- Epoch: a monotonic counter incremented on each restore or detected rollback.
- Checkpoint id: an opaque identifier supplied by middleware, when one exists.

## 2. Ring-buffer layout (POSIX shm, single writer)

```
Header (64 B): magic u32 | version u16 | slot_size u16 | capacity u32 |
               write_seq u64 (seqlock) | epoch u32 | reserved
Slot (80 B):   seq u64 | epoch u32 | prefix_len u32 | ts_ns u64 |
               chain_hash [32] | checkpoint_id [16] | crc32 u32
```

- The parent process publishes one slot at the end of each generation cycle.
  The sidecar owns the segment (`shm_open`, mode 0600), which survives a
  reset of the parent.
- Seqlock read: read `write_seq`, read the slot, read `write_seq` again, and
  repeat if it changed. No blocking lock.
- Each slot's CRC32 is checked. An invalid slot is dropped and counted.

## 3. Detection protocol (on parent restore)

1. The parent restores and computes `h_local` for its current `prefix_len`.
2. It searches the ring for the newest slot with `prefix_len <= local_len`.
3. It compares the hashes. Equal means in sync.
4. Different, or the ring ahead of local state, emits a `DriftEvent`:

```python
@dataclass
class DriftEvent:
    old_epoch: int
    new_epoch: int
    common_prefix_len: int     # binary search over the hash chain
    rolled_back_tokens: int    # ring.prefix_len - common_prefix_len
    checkpoint_id: bytes
    drift_score: float         # rolled_back_tokens / max(ring.prefix_len, 1)
```

The "difference vector" is this discrete record, not a continuous vector.

## 4. Integration that does not stall the pipeline

- The ring read is non-blocking, with a timeout of a few milliseconds. Failure
  is fail-open and increments a counter.
- `DriftEvent` goes to telemetry (structured log, OpenTelemetry span
  attribute, epoch on the response metadata).
- Ring contents are untrusted data. They never enter the prompt as
  instructions. They are observability metadata only.

## 5. Logit weighting (optional and limited)

Default: do not change logits. If the output should signal the event, favor
one marker token for a few steps:

```python
class DriftMarkerProcessor(LogitsProcessor):
    def __init__(self, marker_ids, b_max=2.0, steps=8):
        self.marker_ids, self.b_max, self.steps = marker_ids, b_max, steps
        self.event, self.remaining = None, 0

    def arm(self, ev: DriftEvent):
        self.event, self.remaining = ev, self.steps

    def __call__(self, input_ids, scores):
        if self.remaining > 0 and self.event:
            bias = min(self.b_max, 4.0 * self.event.drift_score)
            scores[:, self.marker_ids] += bias   # marker tokens only
            self.remaining -= 1
        return scores
```

The bias is capped by `b_max`, lasts a few steps, and applies to a fixed set
of ids. A cleaner alternative is a marker carried as metadata outside the
generated text.

## 6. Traceability and tests

- Audit: each `DriftEvent` is recorded with epoch, truncated hashes,
  checkpoint id, and timestamp. The log is append-only.
- Tests: inject synthetic rollbacks of N tokens and check
  `common_prefix_len`; corrupt slots and check that CRC drops them; kill the
  parent and confirm the ring persists; measure the extra latency per cycle
  (target: microseconds).

---

## Later addendum from the same chat: activation-patching variant

(final reply in the chat; also specification only, with no file)

1. Transfer `h_prev ∈ R^{N×d}` (residual stream, output of block `l` for the
   last N positions, captured with `register_forward_hook`). Store fp16/bf16
   in the shm segment (bf16 as uint16). For Qwen2.5-0.5B (d=896), N=32, fp16
   is about 57 KB per slot.
2. Layout:

```
Header (128 B): magic | version | model_fingerprint[32] | layer u16 |
                d u32 | N_max u32 | dtype u8 | capacity u32 | write_seq u64
Slot:           seq u64 | epoch u32 | n_valid u32 | ts_ns u64 |
                tokens_hash[32] | tensor_crc32 u32 | tensor [N_max × d]
```

   `model_fingerprint` is a hash of config, weights, and tokenizer. The reader
   refuses the segment when it does not match. Seqlock plus CRC32. The tensor
   is copied first and the sequence number is published last. Zero-copy:
   `np.ndarray(buffer=shm.buf)` plus `torch.from_numpy`.
3. Application: reduce N positions to a steering vector (mean, or the last
   position); normalize `v = Proj(h_prev)/||Proj||` and apply
   `h += α · ||h_current|| · v` with α at most 0.1–0.2, decaying over a few
   steps. Proj starts as the identity.

```python
def hook(module, inputs, output):
    h = output[0] if isinstance(output, tuple) else output
    if state.active:
        a = state.alpha * state.decay()
        h[:, -1:, :] += a * h[:, -1:, :].norm(dim=-1, keepdim=True) * state.v
    return output
```

4. Ablations: α=0, a random vector of the same norm, a vector from another
   context, and the real `h_prev`. Metrics: perplexity, repetition rate, and
   semantic similarity, by layer and by α.
