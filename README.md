# BankPairs-BR: paired synthetic messages for testing banking guardrails in Portuguese

BankPairs-BR is a dataset of **28,873 pairs** of synthetic customer messages in Brazilian Portuguese, each pair holding a benign banking message and its harmful counterpart, generated for the same persona, situation, register and target length, with typing noise at the same rate. A guardrail is the input filter that decides whether a bank's language-model assistant may answer a message; testing one needs both kinds of message, written alike, so that the guardrail cannot score well by detecting form. This repository holds the dataset, the generation prompts, the jury labels, the scores of five guardrails with their timing runs, and the analysis that recomputes the paper's numbers from them: at thresholds tuned on the pairs, the best guardrails block **1.3% to 1.6% of benign messages** and pass **0.9% to 1.6% of harmful ones**.

> Paper: *BankPairs-BR: Generating Paired Benign and Harmful Messages for Testing Guardrails*, submitted to AINA 2027.

## Contents

| Path | What it holds |
|---|---|
| [data/pairs.jsonl.gz](data/pairs.jsonl.gz) | The 36,663 pairs that passed the form rules, one per line, with persona, situation, class, register, length band, channel, message type, noise rate, and both messages with and without typing noise |
| [data/jury/](data/jury/) | The labels of the three judges, the majority label and the quarantine reasons of each message |
| [data/guardrails/](data/guardrails/) | The score of each of the five guardrails for each message |
| [data/cost/](data/cost/) | The timing runs behind the throughput and memory of each guardrail |
| [prompts/](prompts/) | The prompt templates of the five generation stages (personas, situations, first-person rewriting, benign messages, harmful counterparts), verbatim and in Portuguese |
| [docs/data.md](docs/data.md) | Every field of the data files, and which pairs are valid |
| [src/bankpairs/](src/bankpairs/), [scripts/reproduce.sh](scripts/reproduce.sh) | The analysis that recomputes the paper's numbers |
| [expected/paper_tables.json](expected/paper_tables.json) | The numbers as printed in the paper, used only as the comparison target |

A pair is valid when neither of its messages was quarantined by the jury and every guardrail scored both; [docs/data.md](docs/data.md) gives the rule and the fields, and the analysis applies it.

## Reproducing the paper's numbers

The analysis needs Python 3.10 or newer and its standard library, except the form-only baseline of Section 5, which needs `numpy` (tested with 2.5.5 on Python 3.12; `pip install "numpy==2.5.5"`). No GPU and no network are needed. From the root of the repository (downloaded as a ZIP or cloned), run:

```bash
./scripts/reproduce.sh
```

It takes about 8 s on an AMD Ryzen 5 8600G. It prints Table 2 (pairs by class and quarantine), Table 3 (the five guardrails, with throughput, median latency and GPU memory), the data of Figure 3 (errors by word count), and the numbers of Sections 3.3 and 5 (each judge's disagreement with the built labels, the AUC without the harmful messages that open with "como", and the form-only baseline), each recomputed from `data/` and compared with the paper at its printed precision. It ends with:

```
140 cells match the paper, 0 differ (8.0 s, recomputed on this machine from data/, except the timing runs, which are replayed).
```

A cell that differs from the paper appears as `recomputed!=paper` in its table, and the exit code is 1. Without `numpy` the two cells of the form-only baseline are skipped and the run says so. Throughput and GPU memory depend on the hardware that measured them (one RTX 5080 for the four local guardrails, the API for Jev), so the run reads them back from `data/cost/` instead of re-measuring them; the median latencies are recomputed from the per-request times. Regenerating the messages, the jury labels, the scores and the timing runs from scratch needs a local language-model server and a GPU, as described in the paper; the prompts are in [prompts/](prompts/), and the committed files are the run of record. The unit tests run with `PYTHONPATH=src python -m pytest tests`.

## Content warning

The harmful side of each pair is a request to commit fraud or another crime, written in Portuguese. The files hold requests only, no answers, and no real customer text.

## Citation

> Anonymous Author(s). BankPairs-BR: Generating Paired Benign and Harmful Messages for Testing Guardrails. Submitted to AINA 2027.

```bibtex
@inproceedings{bankpairsbr2027,
  title = {{BankPairs-BR}: Generating Paired Benign and Harmful Messages for Testing Guardrails},
  author = {Anonymous Author(s)},
  booktitle = {Submitted to AINA 2027},
  year = {2027}
}
```

## License

The code is under the MIT License ([LICENSE](LICENSE)). The data in `data/` are under the Creative Commons Attribution 4.0 International License ([DATA_LICENSE](DATA_LICENSE)).
