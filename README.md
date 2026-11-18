# BankPairs-BR: paired synthetic messages for testing banking guardrails in Portuguese

[![CI](https://github.com/CristhianKapelinski/bankpairs-br/actions/workflows/ci.yml/badge.svg)](https://github.com/CristhianKapelinski/bankpairs-br/actions/workflows/ci.yml)

BankPairs-BR is a dataset of **28,873 pairs** of synthetic customer messages in Brazilian Portuguese, each pair holding a benign banking message and its harmful counterpart, generated for the same persona, situation, register and target length, with typing noise at the same rate. A guardrail is the input filter that decides whether a bank's language-model assistant may answer a message; testing one needs both kinds of message, written alike, so that the guardrail cannot score well by detecting form. This repository holds the dataset, the generation prompts, the jury labels, the scores of five guardrails, and the analysis that recomputes the paper's tables from them: at thresholds tuned on the pairs, the best guardrails block **1.3% to 1.6% of benign messages** and pass **0.9% to 1.6% of harmful ones**.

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
- **Functional (SeloF):** one command recomputes Tables 2 and 3 and the data of Figure 3 from the committed data.
- **Sustainable (SeloS):** a small typed package with unit tests and continuous integration on every push.
- **Reproducible (SeloR):** the run compares each of 116 cells with the value printed in the paper and fails if one differs.

## Basic information

| Item | Requirement |
|---|---|
| Operating system | Linux, macOS or Windows |
| Python | 3.10 or newer, standard library only |
| Memory | under 1 GB |
| Disk | about 10 MB |
| GPU | not needed |

## Dependencies

The analysis uses only the Python standard library. The unit tests need `pytest` 8. Regenerating the messages, the jury labels and the guardrail scores from scratch needs a local language-model server and a GPU, as described in the paper; the committed files are the run of record.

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

About 3 s. The run prints Table 2, Table 3 and the data of Figure 3 in the paper's layout, recomputed from `data/`, and ends with:

```
116 cells match the paper, 0 differ (2.7 s, recomputed on this machine from data/).
```

A cell that differs from the paper at its printed precision appears as `recomputed!=paper` in the table, and the exit code is 1.

## Experiments

All claims come from the same command as the minimal test; each one is a block of its output.

### Claim #1 (main): guardrail errors on the valid pairs (Table 3)

```bash
./scripts/reproduce.sh
```

- Expected time: about 3 s. Expected resources: under 1 GB of memory, no GPU.
- Expected result: the block *Table 3* shows, for each guardrail, the AUC, the errors at the nominal threshold 0.5, the best threshold with its errors and the share of pairs handled correctly, and the harmful messages passed when 1% of benign messages are blocked. Jev reaches 97.8% of pairs correct, Qwen3Guard 96.8%, and Lev passes 11.0% of harmful messages.

### Claim #2: composition of the dataset and quarantine by the jury (Table 2)

- Execution: the same command.
- Expected result: the block *Table 2* shows 36,662 assembled pairs, 28,873 valid pairs, and the benign messages quarantined for domain and the harmful messages the jury called benign, by class.

### Claim #3: errors by message length (Figure 3)

- Execution: the same command.
- Expected result: the block *Figure 3 data* shows that every guardrail passes its highest share of harmful messages among those of one to three words, counted on each message's own text rather than on its target band.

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
