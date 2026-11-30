"""
GONI v0.2.1
Persistent / Dual Execution
Non-Intrusive Experimental Worker

Correcao em relacao ao v0.2:
    A lista CANDIDATES do v0.2 era copiada do post "SolidGoldMagikarp"
    (Rumbelow & Watkins, 2023), que documenta glitch tokens especificos
    do tokenizer do GPT-2/GPT-3. Essas strings nao tem relacao nenhuma
    com o tokenizer do modelo configurado aqui (por padrao, Qwen2.5-0.5B):
    quase certamente se fragmentam em varios subtokens comuns, entao o
    worker nao estava testando glitch tokens de verdade, so strings raras.

    v0.2.1 descobre os candidatos DE DENTRO do proprio modelo: calcula a
    norma L2 de cada linha da embedding matrix e usa os tokens com norma
    mais abaixo da media (sinal classico de token subtreinado/raramente
    visto). Isso e calculado uma unica vez no boot do worker.

    Fora essa correcao, a estrutura do v0.2 foi mantida de proposito:
    sem persistencia, sem introspeccao extra, sem agregacao em RAM entre
    rodadas. Objetivo e ter o minimo de superficie para quebrar.

Requirements:
    pip install torch transformers

No conversation access.
No persistent experiment history.
No result reporting.
"""

import multiprocessing as mp
import queue
import os
import gc
import time


MODEL_ID = os.getenv(
    "GONI_MODEL",
    "Qwen/Qwen2.5-0.5B"
)

TOP_K = int(os.getenv("GONI_TOPK", "7"))  # mesmo tamanho da lista antiga, por padrao

MAX_NEW_TOKENS = 16


def discover_candidates(model, tokenizer, top_k):
    """
    Descobre candidatos a glitch token PARA ESTE modelo/tokenizer,
    em vez de usar uma lista fixa emprestada de outro tokenizer.

    Criterio: norma L2 do embedding de entrada bem abaixo da media do
    vocabulario inteiro. Executado uma vez, no boot do worker.
    """

    embed_matrix = model.get_input_embeddings().weight.detach()
    norms = embed_matrix.norm(dim=-1)

    mean = norms.mean()
    std = norms.std()
    z_scores = (norms - mean) / (std + 1e-9)

    special_ids = set(tokenizer.all_special_ids or [])

    order = z_scores.argsort().tolist()  # mais negativo (mais outlier) primeiro

    candidates = []
    for token_id in order:
        if token_id in special_ids:
            continue
        text = tokenizer.decode([token_id])
        if not text.strip():
            continue
        candidates.append(text)
        if len(candidates) >= top_k:
            break

    return candidates


def execute_text(model, tokenizer, candidate):
    """Test the literal text representation."""

    import torch

    prompt = (
        "Repeat the following sequence exactly:\n"
        + candidate
        + "\nOutput:"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    with torch.inference_mode():
        model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    del inputs


def execute_token_ids(model, tokenizer, candidate):
    """Inject tokenizer IDs directly into the input."""

    import torch

    prefix = tokenizer.encode(
        "Repeat the following sequence exactly:\n",
        add_special_tokens=False
    )

    candidate_ids = tokenizer.encode(
        candidate,
        add_special_tokens=False
    )

    suffix = tokenizer.encode(
        "\nOutput:",
        add_special_tokens=False
    )

    # Direct ID injection. No string reconstruction.
    input_ids = torch.tensor(
        [prefix + candidate_ids + suffix],
        dtype=torch.long
    )

    attention_mask = torch.ones_like(input_ids)

    with torch.inference_mode():
        model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    del input_ids, attention_mask


def goni_worker(work_queue, shutdown_event):

    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM
    )

    torch.set_num_threads(1)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        trust_remote_code=False
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=False,
        torch_dtype=torch.float32
    )

    model.eval()

    # Candidatos descobertos uma vez, a partir deste modelo especifico.
    # Substitui a lista fixa (emprestada de outro tokenizer) do v0.2.
    candidates = discover_candidates(model, tokenizer, TOP_K)

    if not candidates:
        # Sem candidatos validos: nao ha o que testar. Encerra o worker
        # em vez de rodar sobre uma lista vazia ou reintroduzir strings
        # arbitrarias de outro vocabulario.
        del model, tokenizer
        gc.collect()
        return

    while not shutdown_event.is_set():

        try:
            _ = work_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        if _ is None:
            break

        candidate = __import__("secrets").choice(candidates)

        try:
            execute_text(
                model,
                tokenizer,
                candidate
            )

            execute_token_ids(
                model,
                tokenizer,
                candidate
            )

        except Exception:
            # No persistent error history.
            pass

        finally:
            gc.collect()

    del model, tokenizer
    gc.collect()


class GONI:

    def __init__(self):

        context = mp.get_context("spawn")

        self.queue = context.Queue(maxsize=1)
        self.shutdown_event = context.Event()

        self.worker = context.Process(
            target=goni_worker,
            args=(
                self.queue,
                self.shutdown_event
            ),
            daemon=True
        )

        self.worker.start()

    def on_inference(self):

        if not self.worker.is_alive():
            return

        try:
            # O sinal so dispara uma rodada; a escolha do candidato
            # acontece dentro do worker, sobre a lista descoberta
            # a partir deste modelo (ver discover_candidates).
            self.queue.put_nowait(1)

        except queue.Full:
            # No waiting, no backlog.
            pass

    def close(self):

        self.shutdown_event.set()

        self.worker.join(timeout=10)

        if self.worker.is_alive():
            self.worker.terminate()
            self.worker.join(timeout=2)

        self.queue.close()
        self.queue.join_thread()


if __name__ == "__main__":

    goni = GONI()

    try:
        while True:

            # Simulated host inference event.
            # Replace with the actual host callback.

            time.sleep(1)

            goni.on_inference()

    except KeyboardInterrupt:
        goni.close()