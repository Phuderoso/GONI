"""
GONI v0.3
Worker isolado para testar como perturbacoes controladas na entrada
afetam a geracao de sequencia em um modelo local.

Escopo e limites (deliberados):
  - Nenhuma gravacao em disco. Nenhum historico persistente.
  - Estado vive somente em variaveis locais do processo worker.
  - Ao encerrar o processo, tudo e descartado pelo SO / GC. Nao ha
    "recuperacao" de estado entre execucoes -- isso nao existe para
    um LLM (ativacoes nao sobrevivem ao forward pass) e este script
    nao finge o contrario.
  - Sem telemetria externa, sem shared memory, sem socket, sem IPC
    alem da fila usada para enviar candidatos ao worker.
  - Resultados sao impressos em stdout (opcional) e podem ser lidos
    pelo host via uma fila de retorno, apenas enquanto o processo
    worker esta vivo. Fechar o processo = perder tudo.

Requisitos: pip install torch transformers
Execucao:   python goni_v0.3.py
Env: GONI_MODEL (default Qwen/Qwen2.5-0.5B), GONI_SEED (opcional)
"""

import gc
import multiprocessing as mp
import os
import queue
import random
import time
import traceback

MODEL_ID = os.getenv("GONI_MODEL", "Qwen/Qwen2.5-0.5B")
SEED = os.getenv("GONI_SEED")  # None => aleatorio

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
# Construcao de entradas: texto vs. IDs diretos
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
    """Roda os dois caminhos de execucao e compara. Nada e persistido."""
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

    del text_ids, direct_ids  # liberado explicitamente; nada sobrevive ao escopo
    return result


# ----------------------------------------------------------------------
# Worker: todo estado e local a esta funcao/processo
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

        # Entrega o resultado para quem estiver escutando AGORA.
        # Se ninguem ler, some -- nao ha fila de historico.
        try:
            result_queue.put_nowait(result)
        except queue.Full:
            try:
                result_queue.get_nowait()  # descarta o anterior nao lido
                result_queue.put_nowait(result)
            except queue.Empty:
                pass

        del result
        gc.collect()

    # Fim de vida do processo: modelo, tokenizer e qualquer estado
    # intermediario somem aqui. Nao ha nada para recuperar depois.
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
        """Chamado a cada evento de inferencia do host. Nunca bloqueia."""
        if not self.worker.is_alive():
            return
        try:
            self.queue.put_nowait(self.rng.choice(CANDIDATES))
            self.submitted += 1
        except queue.Full:
            self.dropped += 1

    def latest_result(self):
        """Le o ultimo resultado disponivel, se houver. Nao bloqueia."""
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
            time.sleep(1)           # simula evento de inferencia do host
            goni.on_inference()
            r = goni.latest_result()
            if r:
                print(goni.stats(), r)
    except KeyboardInterrupt:
        goni.close()