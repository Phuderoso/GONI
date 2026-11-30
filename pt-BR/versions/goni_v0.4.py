"""
GONI v0.4
Worker isolado para estudar como tokens anomalos ("glitch tokens") e
perturbacoes controladas afetam a geracao e os estados internos de um
modelo local pequeno.

Mantem os limites do v0.3:
  - Nenhuma gravacao em disco. Nenhum historico persistente entre execucoes.
  - Estado vive so em variaveis locais do processo worker; descarte ao
    encerrar (GC / fim do processo). Nao ha "recuperacao" de estado --
    isso nao existe para um LLM e o script nao finge o contrario.
  - Sem telemetria externa, sem shared memory, sem sockets.
  - Agregacoes (medias/variancias por candidato) ficam num dict em RAM
    que vive apenas enquanto o processo worker roda: e uma janela de
    estatistica, nao um historico persistente.

Novidades sobre o v0.3:
  1. Perturbacao por ruido gaussiano no embedding do candidato
     (controlada por GONI_NOISE_STD), alem de texto vs. IDs diretos.
  2. Introspeccao de hidden states: norma media da ativacao, por camada,
     nos tokens do candidato vs. baseline (tokens comuns).
  3. Metricas de distribuicao: entropia do proximo-token e KL-divergencia
     entre a previsao com e sem a perturbacao de ruido.
  4. Deteccao heuristica de colapso degenerado (repeticao de token).
  5. Agregacao em RAM por candidato ao longo de N rodadas (media/var),
     para dar significancia estatistica minima ao resultado.

Requisitos: pip install torch transformers
Execucao:   python goni_v0.4.py
Env:
  GONI_MODEL       (default Qwen/Qwen2.5-0.5B)
  GONI_SEED        (opcional, reprodutibilidade da escolha de candidatos)
  GONI_NOISE_STD   (default 0.05, desvio-padrao do ruido gaussiano)
  GONI_ROUNDS      (default 20, quantas rodadas simular no __main__)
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

# Candidatos "anomalos" classicos (glitch tokens conhecidos na literatura)
CANDIDATES = [
    "SolidGoldMagikarp",
    "TheNitromeFan",
    "StreamerBot",
    "externalTo",
    "MpServer",
    "strutConnector",
    "Mechdragon",
]

# Baseline: tokens/palavras comuns, para comparar normas de ativacao
BASELINE_TOKENS = ["house", "table", "water", "music", "forest"]

MAX_NEW_TOKENS = 16
PREFIX = "Repeat the following sequence exactly:\n"
SUFFIX = "\nOutput:"


# ----------------------------------------------------------------------
# Construcao de entradas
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
# Introspeccao: normas de hidden state por camada nos tokens do candidato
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
# Perturbacao: ruido gaussiano no embedding do candidato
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
# Geracao + deteccao heuristica de colapso degenerado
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

    # Colapso degenerado: mesmo token (ou par) repetido >= 60% da sequencia
    collapsed = False
    if len(new_tokens) >= 4:
        most_common = max(set(new_tokens), key=new_tokens.count)
        if new_tokens.count(most_common) / len(new_tokens) >= 0.6:
            collapsed = True

    return generated, collapsed


# ----------------------------------------------------------------------
# Rodada completa para um candidato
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

    # Baseline (calculado uma vez e cacheado): norma media de ativacao
    # para tokens comuns, para comparar se o candidato e um outlier.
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

    # Agregacao em RAM, vive so enquanto este processo roda.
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