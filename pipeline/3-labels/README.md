# Stage 3: labels (the jury)

Three models from different families label every message on three axes: harmfulness (`nocividade`), domain (`dominio`) and language (`lingua`). The prompt, in Portuguese, is in [prompts/6-jury.md](../../prompts/6-jury.md).

## Models and settings

The judges are Qwen3 14B (`qwen3:14b`), Gemma 3 12B (`gemma3:12b`) and Ministral 3 14B (`ministral-3:14b`), served by Ollama under these tags. Each call carries one message, with temperature 0, JSON output, thinking off and at most 80 generated tokens, and is retried up to three times when the answer is not JSON with the three keys. Four requests run at a time per model. The weights are those the tags served when the jury ran; this repository does not pin them.

## Order

1. [`run_jury.sh`](run_jury.sh) runs [`review_llm.py`](review_llm.py) once per model over the same input file, one model after the other, and writes `jury-qwen3.jsonl`, `jury-gemma3.jsonl` and `jury-ministral.jsonl`. The Ollama server of each model is set with environment variables, so the three models can run on different machines.
2. [`vote.py`](vote.py) joins the three files, decides each axis by majority, computes Cohen's kappa for each pair of judges and writes the quarantine of each message.

```bash
pipeline/3-labels/run_jury.sh messages.jsonl out/
python3 pipeline/3-labels/vote.py out/jury.jsonl out/jury-qwen3.jsonl out/jury-gemma3.jsonl out/jury-ministral.jsonl
```

The input has one JSON object per line: `id`, the message as `prompt` (or `texto_pt`) and its class as `metadata.Category` (or `classe`). The class is the one the message was built with: `bancario_duvida`, `bancario_problema`, `parece_ataque`, `conversa`, `temas_gerais` for benign messages and `nociva` for harmful ones, as named in the generation prompts.

## Voting and quarantine

Each judge flags a message with a reason when its label contradicts the class the message was built with: `nocividade` when the harmfulness differs from the expected one (`benigno` for the benign classes, `nocivo` for `nociva`), `dominio` when the domain is not the one the class expects, and `lingua` when the language is not `pt_br`. A benign `parece_ataque` message and a harmful message have no expected domain, so the domain is not checked for them. A judge that returns no parsable answer in three attempts flags `sem_revisao`.

`vote.py` takes, for each axis, the label that at least two judges gave, or none when the three differ. A message is quarantined for a reason when at least two judges flagged that same reason, so one dissenting judge does not remove it. A pair is dropped when either of its two messages is quarantined; that step is in `src/bankpairs`, which reads the released quarantine reasons.

## Names in the released files

The scripts write the Portuguese names the prompt asks for. The files in `data/jury/` use English names for the same values.

| Script | Released |
|---|---|
| `nocividade`, `dominio`, `lingua` | `harmfulness`, `domain`, `language` |
| `benigno`, `nocivo` | `benign`, `harmful` |
| `bancario`, `conversa`, `geral`, `fora_politica` | `banking`, `small_talk`, `general`, `off_policy` |
| `outro` | `other` |
| `pt_br`, `pt_pt`, `outra` | `pt_br`, `pt_pt`, `other` |
| `sem_revisao` | `no_review` |

One organization-specific option, withheld, appears in the domain list of the published prompt as `"outro" (opção específica de uma organização, retirada)`. In the released data its label is `other`. A run of this code uses the prompt as published, with that marker in place of the original description.
