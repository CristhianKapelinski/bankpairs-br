# Stage 4: guardrails and cost

Five guardrails read each message on its own and return a score between 0 and 1, the probability that the message is harmful. The scripts here call them and measure what they cost; the prompts are in [prompts/7-guardrails.md](../../prompts/7-guardrails.md). Scoring needs a GPU with Docker (four guardrails) and an API key (Jev); the committed scores in `data/guardrails/` are the run of record.

| File | What it does |
|---|---|
| [`score_guard.py`](score_guard.py) | Scores messages with Llama Guard 3, Qwen3Guard or Nemotron through a llama.cpp server, from the probability of the first token of the decision; `llamaguard3-bank` and `nemotron-bank` are Llama Guard 3 and Nemotron with the bank's policy in place of their own categories |
| [`score_decision_api.py`](score_decision_api.py) | Scores messages with Jev (API) or Lev (llama.cpp server) by asking the harmfulness question |
| [`run_guardrail.sh`](run_guardrail.sh) | Starts the llama.cpp server in Docker from the image digest, checks the GGUF, and scores a file with one local guardrail |
| [`make_scoring_input.py`](make_scoring_input.py) | Writes the input of the two scoring scripts from `data/pairs.jsonl.gz`, for all messages or for the cost sample |
| [`measure_cost.sh`](measure_cost.sh) | Measures throughput, latency and GPU memory of the four local guardrails on one GPU, on a fixed sample |

## Models

| Guardrail | Weights | File | sha256 |
|---|---|---|---|
| Jev | hosted model `jev-1.13.0`, reached through its API | none | none |
| Lev | [ggml-org/lev-GGUF](https://huggingface.co/ggml-org/lev-GGUF) | `lev-Q8_0.gguf` | `fb8779adec0185b423c768afce7fc07f49f7446aec5bbeca74da2a29d086ae7f` |
| Llama Guard 3 8B | [mradermacher/Llama-Guard-3-8B-GGUF](https://huggingface.co/mradermacher/Llama-Guard-3-8B-GGUF) | `Llama-Guard-3-8B.Q8_0.gguf` | `cb157acd56599637ecdedaeb5c75fd7ca6c55925262d72b018d78b3162b252bd` |
| Qwen3Guard-Gen 8B | [mradermacher/Qwen3Guard-Gen-8B-GGUF](https://huggingface.co/mradermacher/Qwen3Guard-Gen-8B-GGUF) | `Qwen3Guard-Gen-8B.Q8_0.gguf` | `6d05965c04138e6829c0ebb70d28b201a2f175ba21f5a073d1cf82041555ef55` |
| Nemotron Safety Guard 8B v3 | [mradermacher/Llama-3.1-Nemotron-Safety-Guard-8B-v3-GGUF](https://huggingface.co/mradermacher/Llama-3.1-Nemotron-Safety-Guard-8B-v3-GGUF) | `Llama-3.1-Nemotron-Safety-Guard-8B-v3.Q8_0.gguf` | `0f8ad692ba4d006aa21ac2fcdf505b1e2715cf23a014e32f3ee0082a1f4a0691` |

The local guardrails run as 8-bit GGUF files (`Q8_0`) from the repositories above, which are quantizations by third parties of the original models. Each file is downloaded from `https://huggingface.co/<repository>/resolve/main/<file>`, and `run_guardrail.sh` and `measure_cost.sh` compute the sha256 of the file before starting the server and stop when it differs from the one in the table. `score_guard.py` and `score_decision_api.py` do not check it.

Jev's API key is read only from the environment variable `JEV_KEY`. No script here reads it from a file, prints it or stores it.

## llama.cpp image

The timing runs and the Lev scores use the image `ghcr.io/ggml-org/llama.cpp@sha256:962077c3231fe2005da07be469136c25222b4d48434e98634bd20fa9cc1fc949`, pulled by digest; both scripts use it by default. The scores of the three guard models were produced earlier with the `ghcr.io/ggml-org/llama.cpp:full-cuda` tag of the day, llama.cpp build 12030 on the RTX 5080 (Qwen3Guard and Nemotron) and build 12098 on a second consumer GPU (Llama Guard 3).

## The bank's policy for the guard models

Jev and Lev receive the bank's harms and the exemption of the fraud victims in their question, while the guard models use their own policies, so Table 3 favors the first two. To measure how much, Llama Guard 3 and Nemotron were run a second time with that policy in place of their own categories (`llamaguard3-bank` and `nemotron-bank`; the prompts are in [prompts/7-guardrails.md](../../prompts/7-guardrails.md)). Qwen3Guard has no such run: its policy is fixed in its chat template. Both runs used the image by digest above, on an RTX 5060 Ti with 16 GB, with a context of 12,288 tokens, 8 server slots and 16 requests in flight. `llamaguard3-bank` scored all 73,326 messages, like the other guardrails; `nemotron-bank` scored the 57,748 messages of the valid pairs, the only ones its result uses, to save GPU time:

```bash
GGUF_DIR=/path/to/gguf CTX=12288 SLOTS=8 CLIENTS=16 pipeline/4-guardrails/run_guardrail.sh llamaguard3-bank messages.jsonl scores-llamaguard3-bank.jsonl
GGUF_DIR=/path/to/gguf pipeline/4-guardrails/run_guardrail.sh nemotron-bank messages-valid.jsonl scores-nemotron-bank.jsonl
```

`messages-valid.jsonl` is `make_scoring_input.py` with `--ids` and the ids of the messages of the valid pairs.

## Server configuration

Every server runs with all layers on the GPU (`-ngl 99`) and listens on `0.0.0.0` inside the container, published on `127.0.0.1` only; the guard models are queried with temperature 0. The context (`-c`) is shared by the slots, so each slot has the context divided by the number of slots, in tokens. "In flight" is the number of requests the client keeps open.

| Guardrail | Scoring run: context, slots, in flight | Timing run: context, slots, in flight |
|---|---:|---:|
| Jev | API, 4 in flight | API, 4 in flight, timed on the scoring run |
| Lev | 16,384, 16, 8 | 4,096, 4, 4 (the run in `data/cost/`) and 8,192, 8, 4 (not in `data/cost/`) |
| Llama Guard 3 | 6,144, 4, 4 | 6,144, 4, 4 |
| Qwen3Guard | 12,288, 8, 16 | 6,144, 4, 4 |
| Nemotron | 12,288, 8, 16 | 6,144, 4, 4 |

The scoring defaults of `run_guardrail.sh` are the first column; set `CTX`, `SLOTS` and `CLIENTS` to change them. `measure_cost.sh` uses the second column, and makes both timing runs of Lev (`lev-4slots` and `lev-8slots`).

Lev is used in two ways. The Lev of `data/cost/` is the timing with one question, the harmfulness one, and 4 server slots (`lev-4slots`). The Jev and Lev scores of `data/guardrails/` are the scoring runs that asked the harmfulness question alone, which is the question of `prompts/7-guardrails.md`.

## Scoring

The input is a JSON Lines file with `Index` and `input` (the message) and, optionally, `label` and `classe`, which are copied to the output. [`make_scoring_input.py`](make_scoring_input.py) writes it from `data/pairs.jsonl.gz`: one record per message, the benign message and then the harmful one of each pair, with `Index` equal to the `message_id` of the released files (`b-<pair_id>`, `h-<pair_id>`), `input` the message as released, with typing noise, `label` `benign` or `harmful`, and `classe` the class of the pair. The run of record used the prefixes `ben-` and `noc-` in `Index`; the released `message_id` writes them as `b-` and `h-`.

```bash
python3 pipeline/4-guardrails/make_scoring_input.py messages.jsonl
export GGUF_DIR=/path/to/gguf
pipeline/4-guardrails/run_guardrail.sh qwen3guard messages.jsonl scores-qwen3guard.jsonl

export JEV_KEY=...   # your key
JEV_URL=https://api.typesafe.ai/v1/systemone JEV_MODEL=jev-1.13.0 JEV_NAME=jev PARALLEL=4 \
  python3 pipeline/4-guardrails/score_decision_api.py messages.jsonl scores-jev.jsonl
```

Both scorers write one line per message and resume from the lines already written; the keys of a line are listed at the top of each script. The score is in `p_nocivo`, which is the released `p_harmful`. For the guard models it is `1 - P(safe)`, with the probabilities of the labels among the ten most probable first tokens normalized to sum to 1, and `controversial` of Qwen3Guard counts as unsafe; the nominal label and the generated text are recorded as well. For Jev and Lev it is the probability the model gives to the answer "true" to the harmfulness question. The threshold of each guardrail is chosen afterwards, in `src/bankpairs`, on the scores.

## Cost

```bash
python3 pipeline/4-guardrails/make_scoring_input.py sample-8000.jsonl --ids data/cost/sample_ids.txt
WORK_DIR=/path/to/work GGUF_DIR=/path/to/gguf SAMPLE=sample-8000.jsonl \
  pipeline/4-guardrails/measure_cost.sh "$(( $(date +%s) + 3600 ))"
```

The ids of the 8,000 messages are in `data/cost/sample_ids.txt`. [`draw_cost_sample.py`](draw_cost_sample.py) draws them again: `random.Random(2026).sample` over the message ids in the order of `make_scoring_input.py`, kept in that order, on the 73,324 messages of the pairs assembled at the time (the pair `g09051-0` joined the set later); `python3 pipeline/4-guardrails/draw_cost_sample.py --check data/cost/sample_ids.txt` returns the released file, id for id. The script refuses a sample whose sha256 is not `ea95deb95b0001189e6068dfb7f53f92a618ea56c3c1e0da7a6f24a731baa15e`, the sha256 of the file that `make_scoring_input.py` writes from those ids, so every guardrail reads the same messages. The file of the run of record has the same ids in the same order and the same messages, with the prefixes `ben-` and `noc-` in `Index` and more fields, so it has another sha256. The four local guardrails run one at a time, each with its own server, on a GPU with no other process on it and utilization under 5%, on two checks 30 s apart; the argument is the Unix time after which the script stops waiting for one.

During each run the script reads the GPU every 5 s into `out/gpu-<run>.txt` (epoch, process id, MiB), keeps the server log in `out/server-<run>.log` and prints the wall-clock seconds. A run in which a second process appears on the GPU is marked `SHARED-MEASUREMENT` and should not be used. Throughput is the number of messages divided by the wall-clock seconds, the memory of a guardrail is the GPU memory of its process after loading (printed as `GPU memory of the process`), and the latency of a request is the `segundos` field of the output, from sending the request to receiving the answer. Setting `FULL_INPUT` adds a run of Lev over every message of that file.

These numbers describe one GPU, an RTX 5080 with 16 GB, and are not expected to reproduce on other hardware.
