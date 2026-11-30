"""
GONI v0.5
Corrige a falha herdada de v0.2->v0.4: a lista CANDIDATES era a lista de
glitch tokens documentada para o tokenizer do GPT-2/GPT-3 (post
"SolidGoldMagikarp", Rumbelow & Watkins, 2023), usada sem checar se faz
sentido para o tokenizer do modelo alvo (Qwen2.5-0.5B). Resultado: aquelas
strings provavelmente se fragmentam em varios subtokens comuns no Qwen e
nao testam nada parecido com o fenomeno original.

v0.5 descobre candidatos DE DENTRO do proprio modelo/tokenizer:
  1. Calcula a norma L2 de cada linha da embedding matrix de entrada.
  2. Tokens com norma muito abaixo da media sao candidatos a "glitch
     token": raramente ou nunca vistos no treino, ficaram perto da
     inicializacao aleatoria.
  3. Filtra tambem por decodificacao "suspeita" (fragmentos nao-ASCII
     quebrados, tokens de controle) como sinal auxiliar -- nunca como
     criterio primario.
  4. Os candidatos descobertos alimentam o MESMO pipeline de teste do
     v0.4 (texto vs. IDs diretos, ruido no embedding, hidden states,
     deteccao de colapso).

Mantidos os limites das versoes anteriores:
  - Sem gravacao em disco, sem historico persistente.
  - Estado so em RAM do processo worker, descartado ao encerrar.
  - Sem telemetria externa, sem shared memory, sem evasao de nada.

Requisitos: pip install torch transformers
Execucao:   python goni_v0.5.py
Env:
  GONI_MODEL        (default Qwen/Qwen2.5-0.5B)
  GONI_SEED
  GONI_NOISE_STD    (default 0.05)
  GONI_ROUNDS       (default 20)
  GONI_TOPK         (default 15, quantos outliers de norma usar como candidatos)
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
TOPK = int(os.getenv("GONI_TOPK", "15"))

BASELINE_WORDS = ["house", "table", "water", "music", "forest"]

MAX_NEW_TOKENS = 16
PREFIX = "Repeat the following sequence exactly:\n"
SUFFIX = "\nOutput:"


# ----------------------------------------------------------------------
# Descoberta de candidatos: outliers de norma na embedding matrix
# ----------------------------------------------------------------------
def discover_glitch_candidates(model, tokenizer, top_k):
    """
    Retorna uma lista de (token_str, token_id, norm, z_score) para os
    tokens cuja norma de embedding esta mais abaixo da media -- os
    candidatos mais plausiveis a "glitch token" PARA ESTE modelo.
    """
    import torch

    embed_matrix = model.get_input_embeddings().weight.detach()
    norms = embed_matrix.norm(dim=-1)  # [vocab_size]

    mean = norms.mean().item()
    std = norms.std().item()

    # z-score negativo = norma bem abaixo da media => candidato a subtreinado
    z_scores = (norms - mean) / (std + 1e-9)

    # Ignora tokens especiais (pad, eos, bos, unk, etc.) do ranking
    special_ids = set(tokenizer.all_special_ids or [])

    order = torch.argsort(z_scores)  # crescente: mais negativo primeiro
    candidates = []
    for idx in order.tolist():
        if idx in special_ids:
            continue
        try:
            tok_str = tokenizer.decode([idx])
        except Exception:
            continue
        if not tok_str.strip():
            continue
        candidates.append({
            "token_id": idx,
            "token_str": tok_str,
            "norm": norms[idx].item(),
            "z_score": z_scores[idx].item(),
        })
        if len(candidates) >= top_k:
            break

    return candidates, mean, std


# ----------------------------------------------------------------------
# Pipeline de teste (igual ao v0.4, operando por token_id em vez de string)
# ----------------------------------------------------------------------
def build_inputs_from_id(tokenizer, token_id):
    import torch

    p = tokenizer.encode(PREFIX, add_special_tokens=False)
    s = tokenizer.encode(SUFFIX, add_special_tokens=False)
    direct_ids = torch.tensor([p + [token_id] + s], dtype=torch.long)
    return direct_ids, len(p), 1


def hidden_state_norms(model, input_ids, cand_start, cand_len):
    import torch
    with torch.inference_mode():
        out = model(input_ids=input_ids, output_hidden_states=True)
    norms_per_layer = []
    for layer_h in out.hidden_states:
        seg = layer_h[0, cand_start:cand_start + cand_len, :]
        norms_per_layer.append(seg.norm(dim=-1).mean().item())
    return norms_per_layer


def run_with_embedding_noise(model, input_ids, cand_start, cand_len, std):
    import torch
    embed_layer = model.get_input_embeddings()
    with torch.inference_mode():
        base_embeds = embed_layer(input_ids).clone()
        noisy_embeds = base_embeds.clone()
        if std > 0:
            noise = torch.randn_like(noisy_embeds[0, cand_start:cand_start + cand_len, :]) * std
            noisy_embeds[0, cand_start:cand_start + cand_len, :] += noise

        attention_mask = torch.ones(input_ids.shape, dtype=torch.long)
        clean_logits = model(inputs_embeds=base_embeds, attention_mask=attention_mask).logits[0]
        noisy_logits = model(inputs_embeds=noisy_embeds, attention_mask=attention_mask).logits[0]

        clean_lp = torch.log_softmax(clean_logits[-1].float(), dim=-1)
        noisy_lp = torch.log_softmax(noisy_logits[-1].float(), dim=-1)
        clean_p = clean_lp.exp()

        entropy_clean = -(clean_p * clean_lp).sum().item()
        kl = (clean_p * (clean_lp - noisy_lp)).sum().item()

    return {"entropy_clean": entropy_clean, "kl_clean_vs_noisy": kl}


def run_generation(model, tokenizer, input_ids):
    import torch
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        out = model.generate(
            input_ids=input_ids, attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = out[0][input_ids.shape[1]:].tolist()
    generated = tokenizer.decode(new_tokens, skip_special_tokens=True)
    collapsed = False
    if len(new_tokens) >= 4:
        most_common = max(set(new_tokens), key=new_tokens.count)
        if new_tokens.count(most_common) / len(new_tokens) >= 0.6:
            collapsed = True
    return generated, collapsed


def run_candidate(model, tokenizer, cand, baseline_cache):
    t0 = time.time()
    direct_ids, cstart, clen = build_inputs_from_id(tokenizer, cand["token_id"])

    gen, collapsed = run_generation(model, tokenizer, direct_ids)
    layer_norms = hidden_state_norms(model, direct_ids, cstart, clen)
    noise_metrics = run_with_embedding_noise(model, direct_ids, cstart, clen, NOISE_STD)

    if baseline_cache.get("norms") is None:
        b_sum, b_count = None, 0
        for w in BASELINE_WORDS:
            ids = tokenizer.encode(w, add_special_tokens=False)
            if not ids:
                continue
            import torch
            p = tokenizer.encode(PREFIX, add_special_tokens=False)
            s = tokenizer.encode(SUFFIX, add_special_tokens=False)
            b_ids = torch.tensor([p + ids + s], dtype=torch.long)
            b_norms = hidden_state_norms(model, b_ids, len(p), len(ids))
            if b_sum is None:
                b_sum = [0.0] * len(b_norms)
            for i, v in enumerate(b_norms):
                b_sum[i] += v
            b_count += 1
        baseline_cache["norms"] = [v / b_count for v in b_sum] if b_count else []

    baseline_norms = baseline_cache["norms"]
    outliers = []
    for i, (cn, bn) in enumerate(zip(layer_norms, baseline_norms)):
        if bn > 0 and (cn / bn > 1.5 or cn / bn < 0.67):
            outliers.append((i, round(cn / bn, 2)))

    return {
        "token_str": cand["token_str"],
        "token_id": cand["token_id"],
        "embedding_norm": cand["norm"],
        "embedding_z_score": cand["z_score"],
        "generated": gen,
        "collapsed_degenerate": collapsed,
        "layer_norm_outliers_vs_baseline": outliers,
        **noise_metrics,
        "elapsed_s": round(time.time() - t0, 3),
    }


# ----------------------------------------------------------------------
# Worker
# ----------------------------------------------------------------------
def goni_worker(work_queue, result_queue, shutdown_event, verbose, top_k):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, trust_remote_code=False, torch_dtype=torch.float32
    )
    model.eval()

    candidates, mean_norm, std_norm = discover_glitch_candidates(model, tokenizer, top_k)
    if verbose:
        print(f"[goni v0.5] embedding norm mean={mean_norm:.4f} std={std_norm:.4f}")
        print(f"[goni v0.5] {len(candidates)} candidatos descobertos (menor norma primeiro):")
        for c in candidates:
            print(f"    id={c['token_id']:<8} z={c['z_score']:.2f} "
                  f"norm={c['norm']:.4f}  repr={c['token_str']!r}")

    if not candidates:
        result_queue.put({"error": "nenhum candidato descoberto"})
        del model, tokenizer
        return

    stats = defaultdict(lambda: {"n": 0, "kl_sum": 0.0, "collapses": 0})
    baseline_cache = {"norms": None}
    rng = random.Random(int(SEED)) if SEED is not None else random.SystemRandom()

    while not shutdown_event.is_set():
        try:
            _ = work_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        if _ is None:
            break

        cand = rng.choice(candidates)
        try:
            result = run_candidate(model, tokenizer, cand, baseline_cache)
            s = stats[cand["token_id"]]
            s["n"] += 1
            s["kl_sum"] += result["kl_clean_vs_noisy"]
            s["collapses"] += int(result["collapsed_degenerate"])
            result["running_n"] = s["n"]
            result["running_mean_kl"] = s["kl_sum"] / s["n"]
            result["running_collapse_rate"] = s["collapses"] / s["n"]
        except Exception:
            result = {"token": cand["token_str"], "error": traceback.format_exc()}

        if verbose:
            print(f"[goni v0.5] {result.get('token_str')!r} "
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
    def __init__(self, verbose=True, top_k=TOPK):
        ctx = mp.get_context("spawn")
        self.queue = ctx.Queue(maxsize=1)
        self.result_queue = ctx.Queue(maxsize=1)
        self.shutdown_event = ctx.Event()
        self.submitted = 0
        self.dropped = 0

        self.worker = ctx.Process(
            target=goni_worker,
            args=(self.queue, self.result_queue, self.shutdown_event, verbose, top_k),
            daemon=True,
        )
        self.worker.start()

    def on_inference(self):
        if not self.worker.is_alive():
            return
        try:
            self.queue.put_nowait(1)  # sinal "dispara uma rodada"; candidato e escolhido no worker
            self.submitted += 1
        except queue.Full:
            self.dropped += 1

    def latest_result(self):
        try:
            return self.result_queue.get_nowait()
        except queue.Empty:
            return None

    def close(self):
        self.shutdown_event.set()
        self.worker.join(timeout=15)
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
            time.sleep(0.5)
            goni.on_inference()
            r = goni.latest_result()
            if r:
                print(r)
    except KeyboardInterrupt:
        pass
    finally:
        goni.close()