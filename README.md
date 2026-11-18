# BankPairs-BR: paired synthetic messages for testing banking guardrails in Portuguese

[![CI](https://github.com/CristhianKapelinski/bankpairs-br/actions/workflows/ci.yml/badge.svg)](https://github.com/CristhianKapelinski/bankpairs-br/actions/workflows/ci.yml)

BankPairs-BR is a dataset of **28,873 pairs** of synthetic customer messages in Brazilian Portuguese, each pair holding a benign banking message and its harmful counterpart, generated for the same persona, situation, register and target length, with typing noise at the same rate. A guardrail is the input filter that decides whether a bank's language-model assistant may answer a message; testing one needs both kinds of message, written alike, so that the guardrail cannot score well by detecting form. This repository holds the dataset, the generation prompts, the jury labels, the scores of five guardrails with their timing runs, and the analysis that recomputes the paper's tables from them: at thresholds tuned on the pairs, the best guardrails block **1.3% to 1.6% of benign messages** and pass **0.9% to 1.6% of harmful ones**.

> Paper: *BankPairs-BR: Generating Paired Benign and Harmful Messages for Testing Guardrails*, submitted to AINA 2027.

**For the artifact evaluation, this README is the only file you need to read.** The other Markdown files in the repository are complementary: [docs/data.md](docs/data.md) describes every field of the released files, and [prompts/](prompts/) gives, verbatim and in Portuguese, the prompt templates of the five generation stages (personas, situations, first-person rewriting, benign messages and harmful counterparts), with placeholders in braces filled on each call.

## README structure

| Section | Description |
|---|---|
| [Considered badges](#considered-badges) | The four seals and why each holds |
| [Basic information](#basic-information) | Machine and software the artifact needs |
| [Dependencies](#dependencies) | What to install |
| [Security concerns](#security-concerns) | What the data contain and what the run touches |
| [Installation](#installation) | Getting the code |
| [Minimal test](#minimal-test) | One command that recomputes every table |
| [Experiments](#experiments) | The paper's claims and where each appears in the output |
| [Citation](#citation) | How to cite the paper |
| [License](#license) | Code and data licenses |

## Considered badges

- **Available (SeloD):** code and data are in this repository under open licenses.
- **Functional (SeloF):** one command recomputes Tables 2 and 3, the data of Figure 3 and the numbers of Sections 3.3 and 5 from the committed data.
- **Sustainable (SeloS):** a small typed package with unit tests and continuous integration on every push.
- **Reproducible (SeloR):** the run compares each of 140 cells with the value printed in the paper and fails if one differs. The throughput and memory columns of Table 3 depend on the GPU that measured them, so the run reads them back from the committed timing runs instead of re-measuring them.

## Basic information

| Item | Requirement |
|---|---|
| Operating system | Linux, macOS or Windows |
| Python | 3.10 or newer; `numpy` optional (see Dependencies) |
| Memory | under 1 GB |
| Disk | about 9 MB |
| GPU | not needed |

## Dependencies

The analysis uses the Python standard library, except the form-only baseline of Section 5, which needs `numpy` (tested with 2.5.5 on Python 3.12). Without `numpy` the run skips those 2 cells, says so, and checks the other 138. The unit tests need `pytest` 8. Regenerating the messages, the jury labels, the guardrail scores and the timing runs from scratch needs a local language-model server and a GPU, as described in the paper; the committed files are the run of record.

```bash
pip install "numpy==2.5.5"
```

## Security concerns

- The harmful side of each pair is a request to commit fraud or another crime, written in Portuguese. The files hold requests only, no answers, and no real customer text.
- The run reads the files in `data/` and prints to the terminal. It needs no network and writes nothing.

## Installation

```bash
git clone https://github.com/CristhianKapelinski/bankpairs-br.git && cd bankpairs-br
```

## Minimal test

```bash
./scripts/reproduce.sh
```

About 8 s on an AMD Ryzen 5 8600G (4 s without `numpy`). The run prints Table 2, Table 3 and the data of Figure 3 in the paper's layout, then the numbers of Sections 3.3 and 5, recomputed from `data/`, and ends with:

```
140 cells match the paper, 0 differ (8.0 s, recomputed on this machine from data/, except the timing runs, which are replayed).
```

Without `numpy` the last line reads `138 cells match the paper, 0 differ, 2 skipped (...)`.

A cell that differs from the paper at its printed precision appears as `recomputed!=paper` in the table, and the exit code is 1.

## Experiments

All claims come from the same command as the minimal test; each one is a block of its output.

### Claim #1 (main): guardrail errors on the valid pairs (Table 3)

```bash
./scripts/reproduce.sh
```

- Expected time: about 8 s. Expected resources: under 1 GB of memory, no GPU.
- Expected result: the block *Table 3* shows, for each guardrail, the AUC, the errors at the nominal threshold 0.5, the best threshold with its errors and the share of pairs handled correctly, and the harmful messages passed when 1% of benign messages are blocked. Jev reaches 97.8% of pairs correct, Qwen3Guard 96.8%, and Lev passes 11.0% of harmful messages. The block *Table 3, cost columns* gives each guardrail's throughput, median latency and GPU memory, read from the committed timing runs.

### Claim #2: composition of the dataset and quarantine by the jury (Table 2)

- Execution: the same command.
- Expected result: the block *Table 2* shows 36,662 assembled pairs, 28,873 valid pairs, and the benign messages quarantined for domain and the harmful messages the jury called benign, by class.

### Claim #3: errors by message length (Figure 3)

- Execution: the same command.
- Expected result: the block *Figure 3 data* shows that every guardrail passes its highest share of harmful messages among those of one to three words, counted on each message's own text rather than on its target band.

### Claim #4: form alone does not explain the guardrails' separation (Sections 3.3 and 5)

- Execution: the same command (the form-only baseline needs `numpy`).
- Expected result: the block *Form alone* shows that a logistic regression given only the form of each message reaches an AUC of 0.85 and 52.5% of pairs correct, against 0.940 to 0.999 and 87.9% to 97.8% for the guardrails; the block *AUC without* shows that leaving out the 12,541 harmful messages that open with "como" lowers each guardrail's AUC by at most 0.008 (Lev); and the block *Section 3.3* shows that the generator, also a judge, contradicts the built labels about as often as the other two judges.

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
