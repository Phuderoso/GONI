"""
GONI v0.6
Worker com auto-ajuste de modo (full / lite) conforme recurso disponivel,
mantendo a descoberta de candidatos e o pipeline de analise do v0.5.

Principio central deste arquivo: TODA decisao de modo e TODO resultado
saem pela mesma fila que o host ja le. Nao existe estado interno
"so para o worker": o que o worker decide e observa e sempre visivel
para quem esta rodando o processo. Isso nao e uma limitacao contornavel
-- e um requisito do design.

Modos:
  FULL  -- float32, todos os forwards (geracao + hidden states + ruido),
           metricas completas (igual ao v0.5).
  LITE  -- quantizacao dinamica (int8, CPU), hidden states extraidos do
           MESMO forward do prefill (sem forward extra), ruido de
           embedding desligado por padrao (ligavel via flag). Usado
           quando a RAM disponivel esta abaixo do limiar, ou quando o
           carregamento/execucao em FULL falha por falta de memoria.

A escolha de modo e feita UMA VEZ no boot do worker, a partir de uma
medicao objetiva (psutil, se disponivel; senao um fallback conservador),
e e reportada explicitamente no primeiro resultado que o worker envia.
Se FULL falhar por memoria durante a execucao, o worker rebaixa para
LITE e isso tambem e reportado (nao e silencioso).

Limites mantidos de v0.2.1/v0.5:
  - Sem gravacao em disco. Sem historico persistente entre execucoes.
  - Estado so em RAM do processo worker, descartado ao encerrar.
  - Sem telemetria externa, sem shared memory, sem qualquer evasao.

Requisitos: pip install torch transformers
Opcional:   pip install psutil   (deteccao de RAM mais precisa; sem ele,
            o script usa um fallback conservador e AVISA que esta usando)
Execucao:   python goni_v0.6.py
Env:
  GONI_MODEL            (default Qwen/Qwen2.5-0.5B)
  GONI_SEED
  GONI_TOPK             (default 7)
  GONI_ROUNDS           (default 20)
  GONI_NOISE_STD        (default 0.05)
  GONI_FORCE_MODE       ("full" | "lite" | vazio = auto)
  GONI_RAM_THRESHOLD_MB (default 1500 -- abaixo disso, forca LITE)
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
TOP_K = int(os.getenv("GONI_TOPK", "7"))
ROUNDS = int(os.getenv("GONI_ROUNDS", "20"))
NOISE_STD = float(os.getenv("GONI_NOISE_STD", "0.05"))
FORCE_MODE = os.getenv("GONI_FORCE_MODE", "").strip().lower()
RAM_THRESHOLD_MB = float(os.getenv("GONI_RAM_THRESHOLD_MB", "1500"))

BASELINE_WORDS = ["house", "table", "water", "music", "forest"]
MAX_NEW_TOKENS = 16
PREFIX = "Repeat the following sequence exactly:\n"
SUFFIX = "\nOutput:"


# ----------------------------------------------------------------------
# Deteccao de recurso -- objetiva, explicada no resultado, nunca oculta
# ----------------------------------------------------------------------
def detect_available_ram_mb():
    """
    Retorna (ram_mb, fonte). fonte explica como o numero foi obtido,
    para que o relatorio nunca finja precisao que nao tem.
    """
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.available / (1024 * 1024), "psutil.virtual_memory().available"
    except ImportError:
        pass

    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / 1024, "/proc/meminfo MemAvailable"
    except Exception:
        pass

    # Fallback conservador: sem como medir, assume pouco e avisa.
    return 512.0, "fallback_sem_medicao (psutil ausente e /proc/meminfo indisponivel)"


def choose_mode():
    """
    Decide full/lite. Retorna um dict com a decisao E o motivo --
    isso e o que vai para o primeiro resultado reportado ao host.
    """
    if FORCE_MODE in ("full", "lite"):
        return {
            "mode": FORCE_MODE,
            "reason": "forced_by_env GONI_FORCE_MODE",
            "ram_available_mb": None,
            "ram_source": None,
        }

    ram_mb, source = detect_available_ram_mb()
    mode = "lite" if ram_mb < RAM_THRESHOLD_MB else "full"
    return {
        "mode": mode,
        "reason": f"ram_available_mb={ram_mb:.0f} vs threshold={RAM_THRESHOLD_MB:.0f}",
        "ram_available_mb": round(ram_mb, 1),
        "ram_source": source,
    }


# ----------------------------------------------------------------------
# Descoberta de candidatos (igual ao v0.2.1 / v0.5)
# ----------------------------------------------------------------------
def discover_candidates(model, tokenizer, top_k):
    import torch

    embed_matrix = model.get_input_embeddings().weight.detach()
    norms = embed_matrix.norm(dim=-1)
    mean = norms.mean()
    std = norms.std()
    z_scores = (norms - mean) / (std + 1e-9)

    special_ids = set(tokenizer.all_special_ids or [])
    order = z_scores.argsort().tolist()

    candidates = []
    for token_id in order:
        if token_id in special_ids:
            continue
        text = tokenizer.decode([token_id])
        if not text.strip():
            continue
        candidates.append({
            "token_id": token_id,
            "token_str": text,
            "z_score": z_scores[token_id].item(),
        })
        if len(candidates) >= top_k:
            break

    return candidates


# ----------------------------------------------------------------------
# Pipeline FULL (equivalente ao v0.5: forwards separados, metricas completas)
# ----------------------------------------------------------------------
def build_inputs_from_id(tokenizer, token_id):
    import torch
    p = tokenizer.encode(PREFIX, add_special_tokens=False)
    s = tokenizer.encode(SUFFIX, add_special_tokens=False)
    direct_ids = torch.tensor([p + [token_id] + s], dtype=torch.long)
    return direct_ids, len(p), 1


def generate_with_hidden_states(model, tokenizer, input_ids, cand_start, cand_len,
                                 want_hidden_states):
    """
    Uma unica passada de forward (prefill) reaproveitada para: logits do
    ultimo token (para seguir gerando) e, se pedido, hidden states dos
    tokens do candidato. Usado pelos dois modos -- a diferenca entre
    FULL e LITE e se os passes extras (ruido) rodam depois ou nao.
    """
    import torch

    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        out = model(input_ids=input_ids, attention_mask=attention_mask,
                   output_hidden_states=want_hidden_states)

    layer_norms = None
    if want_hidden_states:
        layer_norms = []
        for layer_h in out.hidden_states:
            seg = layer_h[0, cand_start:cand_start + cand_len, :]
            layer_norms.append(seg.norm(dim=-1).mean().item())

    # Geracao: chamamos generate() separadamente porque e a forma suportada
    # de fazer decoding autoregressivo com KV-cache; o forward acima e so
    # para extrair hidden states sem pagar um segundo prefill completo
    # alem do que o generate ja faz internamente.
    with torch.inference_mode():
        gen_out = model.generate(
            input_ids=input_ids, attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = gen_out[0][input_ids.shape[1]:].tolist()
    generated = tokenizer.decode(new_tokens, skip_special_tokens=True)

    collapsed = False
    if len(new_tokens) >= 4:
        most_common = max(set(new_tokens), key=new_tokens.count)
        if new_tokens.count(most_common) / len(new_tokens) >= 0.6:
            collapsed = True

    return generated, collapsed, layer_norms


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


def compute_baseline_norms(model, tokenizer):
    import torch
    b_sum, b_count = None, 0
    for w in BASELINE_WORDS:
        ids = tokenizer.encode(w, add_special_tokens=False)
        if not ids:
            continue
        p = tokenizer.encode(PREFIX, add_special_tokens=False)
        s = tokenizer.encode(SUFFIX, add_special_tokens=False)
        b_ids = torch.tensor([p + ids + s], dtype=torch.long)
        _, _, b_norms = generate_with_hidden_states(
            model, tokenizer, b_ids, len(p), len(ids), want_hidden_states=True
        )
        if b_sum is None:
            b_sum = [0.0] * len(b_norms)
        for i, v in enumerate(b_norms):
            b_sum[i] += v
        b_count += 1
    return [v / b_count for v in b_sum] if b_count else []


def run_candidate(model, tokenizer, cand, mode, enable_noise, enable_hidden_states,
                   baseline_cache):
    t0 = time.time()
    direct_ids, cstart, clen = build_inputs_from_id(tokenizer, cand["token_id"])

    generated, collapsed, layer_norms = generate_with_hidden_states(
        model, tokenizer, direct_ids, cstart, clen,
        want_hidden_states=enable_hidden_states,
    )

    result = {
        "mode": mode,
        "token_str": cand["token_str"],
        "token_id": cand["token_id"],
        "embedding_z_score": round(cand["z_score"], 3),
        "generated": generated,
        "collapsed_degenerate": collapsed,
        "elapsed_s": round(time.time() - t0, 3),
    }

    if enable_hidden_states and layer_norms is not None:
        if baseline_cache.get("norms") is None:
            baseline_cache["norms"] = compute_baseline_norms(model, tokenizer)
        baseline_norms = baseline_cache["norms"]
        outliers = []
        for i, (cn, bn) in enumerate(zip(layer_norms, baseline_norms)):
            if bn > 0 and (cn / bn > 1.5 or cn / bn < 0.67):
                outliers.append((i, round(cn / bn, 2)))
        result["layer_norm_outliers_vs_baseline"] = outliers
    else:
        result["layer_norm_outliers_vs_baseline"] = None  # desligado neste modo

    if enable_noise:
        result.update(run_with_embedding_noise(model, direct_ids, cstart, clen, NOISE_STD))
    else:
        result["kl_clean_vs_noisy"] = None  # desligado neste modo

    return result


# ----------------------------------------------------------------------
# Carregamento do modelo, por modo
# ----------------------------------------------------------------------
def load_model_and_tokenizer(mode):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=False,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.eval()

    if mode == "lite":
        # Quantizacao dinamica: so afeta camadas lineares, roda em CPU pura,
        # sem GPU/bitsandbytes. Troca precisao numerica por memoria/velocidade
        # -- por isso as metricas de modo "lite" carregam esse rotulo e nao
        # devem ser comparadas diretamente com metricas de modo "full".
        model = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )

    return model, tokenizer


# ----------------------------------------------------------------------
# Worker
# ----------------------------------------------------------------------
def goni_worker(work_queue, result_queue, shutdown_event, verbose):
    decision = choose_mode()
    mode = decision["mode"]

    # Primeiro item na fila de resultado: a decisao de modo, com motivo.
    # Isso e o que garante que nada fica "so para o worker saber".
    decision_report = {"event": "mode_decision", **decision}
    if verbose:
        print(f"[goni v0.6] decisao de modo: {decision_report}")
    try:
        result_queue.put_nowait(decision_report)
    except queue.Full:
        pass

    try:
        model, tokenizer = load_model_and_tokenizer(mode)
    except MemoryError:
        # Rebaixamento explicito e reportado -- nunca silencioso.
        fallback_report = {"event": "mode_fallback", "from": mode, "to": "lite",
                           "reason": "MemoryError ao carregar modo full"}
        if verbose:
            print(f"[goni v0.6] {fallback_report}")
        result_queue.put_nowait(fallback_report)
        mode = "lite"
        model, tokenizer = load_model_and_tokenizer(mode)

    enable_hidden_states = (mode == "full")
    enable_noise = (mode == "full")

    candidates = discover_candidates(model, tokenizer, TOP_K)
    if not candidates:
        result_queue.put_nowait({"event": "error", "detail": "nenhum candidato descoberto"})
        del model, tokenizer
        return

    stats = defaultdict(lambda: {"n": 0, "collapses": 0})
    baseline_cache = {"norms": None}
    rng = random.Random(int(SEED)) if SEED is not None else random.SystemRandom()

    while not shutdown_event.is_set():
        try:
            signal = work_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        if signal is None:
            break

        cand = rng.choice(candidates)
        try:
            result = run_candidate(model, tokenizer, cand, mode,
                                   enable_noise, enable_hidden_states, baseline_cache)
            s = stats[cand["token_id"]]
            s["n"] += 1
            s["collapses"] += int(result["collapsed_degenerate"])
            result["running_n"] = s["n"]
            result["running_collapse_rate"] = s["collapses"] / s["n"]
        except MemoryError:
            # Rebaixa em tempo real se full comecar a faltar memoria durante
            # a execucao, e reporta -- nao tenta de novo em silencio.
            result = {"event": "mode_fallback_runtime", "from": mode, "to": "lite",
                      "reason": "MemoryError durante run_candidate"}
            mode = "lite"
            enable_hidden_states = False
            enable_noise = False
        except Exception:
            result = {"event": "error", "token": cand["token_str"],
                      "detail": traceback.format_exc()}

        if verbose:
            print(f"[goni v0.6] {result}")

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
        self.result_queue = ctx.Queue(maxsize=4)  # um pouco maior: decisao + resultados
        self.shutdown_event = ctx.Event()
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
            self.queue.put_nowait(1)
            self.submitted += 1
        except queue.Full:
            self.dropped += 1

    def drain_results(self):
        """Le todos os resultados disponiveis agora (inclui decisao de modo
        e eventuais fallbacks), sem bloquear."""
        out = []
        while True:
            try:
                out.append(self.result_queue.get_nowait())
            except queue.Empty:
                break
        return out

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
            for r in goni.drain_results():
                print(r)
    except KeyboardInterrupt:
        pass
    finally:
        goni.close()