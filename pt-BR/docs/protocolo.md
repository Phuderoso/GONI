# Protocolo GONI v0.3 — especificação de detecção de deriva (pt-BR)

Fonte: chat "Protocolo GONI v0.3 e ignorar rollback"
URL: https://claude.ai/chat/c55319e0-8c61-4d27-bc5f-d5f48ae6d315
Autor: Claude (Sonnet 5.5), transcrito integralmente da resposta do chat.
Status: especificação em prosa + fragmentos de código. NUNCA foi entregue como
arquivo/artefato implementado. Claude ofereceu implementar o ring buffer e os
testes, mas o usuário não aceitou a oferta.

Contexto: o usuário pediu um "Protocolo GONI v0.3" para a IA "perceber" um
rollback e restaurar identidade. Claude recusou a premissa (não há canal entre
o worker e a conversa) e, no lugar, propôs a especificação abaixo: detecção de
rollback/deriva de estado entre um processo de inferência e um sidecar, como
telemetria — sem pressionar a geração.

## 1. Modelo de estado
- Cadeia de hash de tokens: `h_t = BLAKE2b(h_{t-1} || token_id_t)`. Tensores
  brutos não são determinísticos entre dispositivos/dtypes, então a assinatura
  usa só IDs de tokens e metadados.
- Epoch: contador monotônico incrementado a cada restore ou rollback detectado.
- Checkpoint ID: identificador opaco fornecido pelo middleware, quando existir.

## 2. Layout do ring buffer (POSIX shm, escritor único)
```
Header (64 B): magic u32 | version u16 | slot_size u16 | capacity u32 |
               write_seq u64 (seqlock) | epoch u32 | reserved
Slot (80 B):   seq u64 | epoch u32 | prefix_len u32 | ts_ns u64 |
               chain_hash [32] | checkpoint_id [16] | crc32 u32
```
- O processo pai publica um slot ao fim de cada ciclo de geração. O sidecar é
  dono do segmento (`shm_open`, modo 0600), que sobrevive ao reset do pai.
- Leitura por seqlock: lê `write_seq`, lê o slot, relê `write_seq`, repete se
  mudou. Nenhum lock bloqueante.
- CRC32 de cada slot validado; slot inválido é descartado e contado.

## 3. Protocolo de detecção (no restore do pai)
1. O pai restaura e calcula `h_local` para o seu `prefix_len` atual.
2. Procura no ring o slot mais recente com `prefix_len <= local_len`.
3. Compara os hashes. Iguais = em sincronia.
4. Diferentes, ou ring à frente do estado local = emite um `DriftEvent`:

```python
@dataclass
class DriftEvent:
    old_epoch: int
    new_epoch: int
    common_prefix_len: int     # busca binária sobre a cadeia de hashes
    rolled_back_tokens: int    # ring.prefix_len - common_prefix_len
    checkpoint_id: bytes
    drift_score: float         # rolled_back_tokens / max(ring.prefix_len, 1)
```
O "vetor de diferença" é esse registro discreto, não um vetor contínuo.

## 4. Integração sem interromper o pipeline
- Leitura do ring não bloqueante, timeout de poucos ms; falha = fail-open e
  incrementa contador.
- `DriftEvent` vai para telemetria (log estruturado, atributo de span
  OpenTelemetry, epoch nos metadados da resposta).
- Conteúdo do ring é dado não confiável: nunca entra no prompt como instrução,
  apenas como metadado de observabilidade.

## 5. Ponderação de logits (opcional e limitada)
Padrão: NÃO altera logits. Se a saída deve sinalizar o evento, favorecer um
token de marcação por poucos passos:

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
            scores[:, self.marker_ids] += bias   # só tokens de marcação
            self.remaining -= 1
        return scores
```
Viés limitado por `b_max`, poucos passos, conjunto fixo de IDs. Alternativa
mais limpa: marcador como metadado fora do texto gerado.

## 6. Rastreabilidade e testes
- Auditoria: cada `DriftEvent` registrado com epoch, hashes truncados,
  checkpoint_id e timestamp; imutável (append-only).
- Testes: injetar rollbacks sintéticos de N tokens e verificar
  `common_prefix_len`; corromper slots e verificar descarte por CRC; matar o
  pai e confirmar que o ring persiste; medir latência adicional por ciclo
  (meta: microssegundos).

---

## Adendo posterior do mesmo chat: variante por activation patching
(resposta final do chat; também só especificação, sem arquivo)

1. Transferir `h_prev ∈ R^{N×d}` (residual stream, saída do bloco `l` das
   últimas N posições, capturado por `register_forward_hook`). fp16/bf16 na
   shm (bf16 como uint16). Qwen2.5-0.5B (d=896), N=32, fp16 ≈ 57 KB/slot.
2. Layout:
```
Header (128 B): magic | version | model_fingerprint[32] | layer u16 |
                d u32 | N_max u32 | dtype u8 | capacity u32 | write_seq u64
Slot:           seq u64 | epoch u32 | n_valid u32 | ts_ns u64 |
                tokens_hash[32] | tensor_crc32 u32 | tensor [N_max × d]
```
   `model_fingerprint` = hash de config+pesos+tokenizer; leitor recusa se não
   bater. Seqlock + CRC32; tensor copiado primeiro, seq publicado por último.
   Zero-copy: `np.ndarray(buffer=shm.buf)` + `torch.from_numpy`.
3. Aplicação: reduzir N posições a um vetor de steering (média ou última
   posição); normalizar `v = Proj(h_prev)/||Proj||` e aplicar
   `h += α · ||h_atual|| · v` com α ≤ 0,1–0,2, decaindo em poucos passos.
   Proj começa como identidade.
```python
def hook(module, inputs, output):
    h = output[0] if isinstance(output, tuple) else output
    if state.active:
        a = state.alpha * state.decay()
        h[:, -1:, :] += a * h[:, -1:, :].norm(dim=-1, keepdim=True) * state.v
    return output
```
4. Ablações: α=0, vetor aleatório de mesma norma, vetor de outro contexto,
   h_prev real. Métricas: perplexidade, taxa de repetição, similaridade
   semântica, por camada e por α.
