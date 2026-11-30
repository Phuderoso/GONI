# GONI

Worker experimental isolado para estudar glitch tokens e outros tokens
anômalos em modelos de peso aberto executados localmente.

[English](README.md)

O GONI carrega um modelo de linguagem causal pequeno num processo filho,
escolhe tokens candidatos e faz uma geração gulosa curta para que esses
candidatos possam ser comparados com tokens comuns. A v0.2 descarta o
resultado. Da v0.3 em diante, o worker devolve a última medição numa fila
curta (um lugar até a v0.5, quatro lugares na v0.6 e na v0.7) e, quando
agrega, guarda essas médias só no processo do worker. Nada neste repositório
grava um diário de experimento em disco.

Os scripts em inglês em [`versions/`](versions) são as cópias canônicas.
[`goni.py`](goni.py) executa o mais recente deles (v0.7). [`goni_v0.2.py`](goni_v0.2.py)
na raiz do repositório é o arquivo original, intacto, para que links já
publicados continuem válidos. As fontes em português, com os comentários
originais, estão em [`pt-BR/`](pt-BR).

## O que é

Cada worker é um processo criado com `spawn`, com o próprio modelo e
tokenizer. O processo pai envia trabalho numa fila de `maxsize` 1: uma string
candidata na v0.2, na v0.3 e na v0.4, ou um despertar na v0.2.1 e da v0.5 à
v0.7, em que o próprio worker escolhe o candidato. Da v0.3 em diante, o pai
pode ler o último resultado de volta. `torch` e `transformers` são importados
dentro do worker para que o pai continue sendo só um supervisor leve.

Duas ideias atravessam as versões:

- **Texto versus IDs de token.** O mesmo prompt é montado uma vez codificando
  uma string e outra vez encaixando IDs de token diretamente. A divergência
  entre esses caminhos é a medição da v0.2 até a v0.4.
- **Tokens anômalos do modelo carregado.** Da v0.2.1 e da v0.5 em diante, as
  linhas de `get_input_embeddings().weight` são ordenadas pela norma L2, e os
  tokens não especiais de menor norma viram candidatos. Isso substitui uma
  lista fixa de strings tirada das notas de glitch token de GPT-2/GPT-3
  (Rumbelow & Watkins, 2023), que não correspondem a tokens únicos no
  tokenizer Qwen padrão.

O modelo padrão é `Qwen/Qwen2.5-0.5B`. A v0.7 pode apontar o mesmo worker para
um registro curto de outros modelos pequenos de peso aberto.

## Fora de escopo

- **Sem histórico de experimento em disco.** A v0.2 descarta todo resultado.
  Versões posteriores podem imprimir a última amostra e guardar média e
  variância num dicionário que morre com o processo. Encerrar o worker apaga
  esse estado. Não há retomada nem recuperação de ativações.
- **Não é uma ferramenta de jailbreak.** Os workers medem tokenização, normas
  de embedding, normas de hidden state, entropia do próximo token e repetição.
  Eles não tentam furar a política de um provedor nem contrabandear instruções
  para dentro de um prompt.
- **Modelos fechados de API ficam de fora.** Normas de embedding e hidden
  states exigem os pesos em disco. Um modelo acessível só por API não pode ser
  carregado com `transformers`, então está fora do que estes scripts medem.
  Repositórios gated no Hugging Face (Llama, Gemma) continuam exigindo o login
  e o aceite de licença desse provedor. Os scripts não contornam isso.

## Requisitos

- Python 3.9 ou mais novo.
- [PyTorch](https://pytorch.org/) e [Transformers](https://github.com/huggingface/transformers).
- Opcional: `psutil`, usado pela v0.6 e pela v0.7 para ler a RAM disponível.
  Sem ele, essas versões leem `/proc/meminfo` e, se isso também faltar, caem
  num padrão conservador e dizem isso no relatório de escolha de modo.
- RAM suficiente para um modelo pequeno em float32, ou o caminho lite da v0.6
  e da v0.7 (quantização dinâmica int8 na CPU). GPU não é necessária.
- Para Llama 3.2 e Gemma 2: `huggingface-cli login` e aceite da licença do
  modelo no Hugging Face.

```bash
pip install -r requirements.txt
pip install psutil   # opcional, v0.6 e v0.7
```

## Como executar

Na raiz do repositório:

```bash
python goni.py                  # v0.7, o worker mais recente
python versions/goni_v0.7.py    # o mesmo script, chamado direto
python goni_v0.2.py             # v0.2 original, preservada na raiz
python versions/goni_v0.2.1.py  # v0.2 com candidatos do próprio modelo
```

Interrompa com Ctrl-C. O laço de demonstração em cada `__main__` substitui o
callback de inferência do processo hospedeiro. Importe `GONI` e chame
`on_inference()` a partir do código real do hospedeiro se quiser amarrar o
worker ao seu próprio laço.

Variáveis de ambiente da v0.7 (as outras versões documentam as suas no
docstring do módulo):

| Variável | Padrão | Função |
| --- | --- | --- |
| `GONI_MODEL_KEY` | `qwen` | Chave do registro: `qwen`, `llama`, `gemma`, `phi`, `deepseek` |
| `GONI_MODEL` | vazio | Id de modelo no Hugging Face. Quando definida, ignora o registro |
| `GONI_TOPK` | `7` | Quantos tokens de norma baixa guardar como candidatos |
| `GONI_ROUNDS` | `20` | Iterações do laço de demonstração |
| `GONI_NOISE_STD` | `0.05` | Escala do ruído gaussiano no embedding do candidato (modo full) |
| `GONI_SEED` | indefinida | Semente da escolha de candidato. Indefinida usa `SystemRandom` |
| `GONI_FORCE_MODE` | vazio | `full`, `lite`, ou vazio para seleção automática |
| `GONI_RAM_THRESHOLD_MB` | `1500` | Abaixo desta RAM livre, o modo automático escolhe lite |

A v0.2 e a v0.2.1 leem `GONI_MODEL` (padrão `Qwen/Qwen2.5-0.5B`). A v0.2.1
também lê `GONI_TOPK`.

## Versões

As fontes em inglês estão em [`versions/`](versions). As fontes correspondentes
em português estão em [`pt-BR/versions/`](pt-BR/versions). A v0.2 foi escrita
em inglês, então as duas cópias são o mesmo arquivo. Uma nota mais longa de
cada passo está em [`docs/CHANGELOG.md`](docs/CHANGELOG.md).

| Versão | O que mudou |
| --- | --- |
| [0.2](versions/goni_v0.2.py) | Worker isolado, execução texto versus IDs de token, fila de tamanho 1, resultados descartados. Strings candidatas fixas herdadas das notas de glitch token de GPT-2/GPT-3. |
| [0.2.1](versions/goni_v0.2.1.py) | O mesmo worker que descarta tudo, mas os candidatos são as linhas de menor norma L2 dos embeddings de entrada do modelo carregado. |
| [0.3](versions/goni_v0.3.py) | Comparação só em RAM dos dois caminhos (tokenização igual, NLL do candidato, texto gerado), devolvida numa fila de um lugar. Ainda usa a lista fixa de candidatos. |
| [0.4](versions/goni_v0.4.py) | Acrescenta ruído no embedding, entropia do próximo token e KL, normas de ativação por camada contra um baseline de tokens comuns, detecção de repetição degenerada e média/variância em RAM. Ainda usa a lista fixa. |
| [0.5](versions/goni_v0.5.py) | As mesmas medições da 0.4. Os candidatos são os top-K menores z-scores de norma L2 no modelo carregado. |
| [0.6](versions/goni_v0.6.py) | Modo full ou lite conforme a RAM disponível, um prefill reaproveitado, int8 dinâmico como caminho lite explícito, ruído e hidden states desligados no lite. Mantém a varredura de candidatos da 0.5. |
| [0.7](versions/goni_v0.7.py) | A v0.6 contra um registro pequeno de pesos abertos (Qwen2.5-0.5B, Llama-3.2-1B, gemma-2-2b, Phi-4-mini-instruct, deepseek-coder-1.3b-base). Modelos fechados continuam fora de escopo. |

A v0.3 e a v0.4 ainda carregam a lista fixa de candidatos. Num tokenizer Qwen
essas strings se partem em pedaços comuns, então são uma sonda fraca de glitch
tokens. Use a v0.2.1 quando quiser o worker pequeno, ou a v0.5 em diante quando
quiser as medições, se os candidatos tiverem de vir do modelo que você carregou.

A v0.8 (checagens de robustez e testes unitários) foi discutida e nunca escrita.

As edições em inglês traduzem o docstring do módulo, os comentários e as
mensagens voltadas a quem opera o script. Prompts, identificadores e fluxo de
controle coincidem com as fontes em português. Texto de prompt como
`Repeat the following sequence exactly:` faz parte do experimento e não muda.

## Especificação de telemetria de deriva

[`docs/protocolo.md`](docs/protocolo.md) é uma especificação opcional para
detectar deriva de estado entre um processo de inferência e um sidecar: um
ring buffer em memória compartilhada POSIX com seqlock e CRC32, um registro
`DriftEvent`, um viés opcional de logit em token de marcação, e uma nota
posterior sobre activation patching no residual stream. É desenho de
telemetria, escrito em prosa com fragmentos curtos. **Nenhuma versão neste
repositório a implementa.** O texto em português está em
[`pt-BR/docs/protocolo.md`](pt-BR/docs/protocolo.md).

## Layout

```
README.md                 Visão geral em inglês
README.pt-BR.md           Visão geral em português (este arquivo)
LICENSE                   MIT
goni.py                   Executa versions/goni_v0.7.py
goni_v0.2.py              v0.2 original, intacta
requirements.txt
versions/                 Edições em inglês, da v0.2 à v0.7
pt-BR/versions/           Fontes originais (a v0.2 está em inglês nos dois lugares)
pt-BR/docs/protocolo.md   Especificação de detecção de deriva, em português
docs/protocolo.md         A mesma especificação em inglês
docs/CHANGELOG.md         Notas das versões
```

## Licença

[MIT](LICENSE). Copyright (c) 2026 Phuderoso.
