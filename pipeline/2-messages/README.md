# Stage 2: benign messages, counterparts, form rules and typing noise

This stage turns the personas and situations of stage 1 into benign messages, writes a harmful counterpart for each one, keeps the pairs that pass the form rules and adds typing noise. It writes `data/generation/benign_candidates.jsonl.gz`, `data/generation/counterparts.jsonl.gz`, `data/generation/rules.json` and the pairs of `data/pairs.jsonl.gz`. The prompts are in [prompts/4-benign-messages.md](../../prompts/4-benign-messages.md) and [prompts/5-harmful-counterparts.md](../../prompts/5-harmful-counterparts.md).

## Requirements

Ollama serving `qwen3:14b` for the two generation scripts; the tag is the one the run used, and the image digest was not recorded. The sampling options are in the scripts: temperature 1.0 and nucleus sampling 0.99 for the benign messages, temperature 0.8 for the counterparts, thinking off. The options the scripts do not set come from the model's defaults in Ollama's library (`ollama show qwen3:14b --parameters`: top-k 20, top-p 0.95, repeat penalty 1), so both sides sample with top-k 20 and the counterparts with nucleus 0.95. The model is not seeded, so a new run does not return the same messages. The two generation scripts use only the standard library of Python 3.10 or newer.

MulTypo 0.1.1 (`pip install multypo==0.1.1`, which also installs `stanza` and with it PyTorch) for the keyboard errors of `typing_noise.py`, which `build_pairs.py` imports. `langdetect` 1.0.9 is optional for `check_rules.py`.

## Order

1. `run_scale.sh <n_calls> <workdir>` draws the calls and runs, in four parts that can use two Ollama servers (`OLLAMA_HOST_A`, `OLLAMA_HOST_B`), `generate_benign.py` twice (the second pass retries the calls that kept nothing) and then `generate_counterparts.py`. The work directory holds `personas.jsonl.gz` and `situations.jsonl.gz`, which are `data/generation/personas.jsonl.gz` and `situations.jsonl.gz` of stage 1. `run_pilot.sh <workdir> [n_calls]` does the same on one machine for 100 calls and goes on to `build_pairs.py`.
2. `build_pairs.py` joins the two files (JSON Lines, plain or gzipped, so the files of `data/generation/` can be passed as they are), applies the form rules, drops the pair whose harmful message leaves the length limits and adds typing noise through `typing_noise.py`. It writes the pairs, the input of the labelling stage ([pipeline/3-labels](../3-labels)) and the count of messages lost to each rule.
3. `check_rules.sh <workdir>` runs `check_rules.py` (duplicates within a side, optional overlap with reference files given as NAME=PATH arguments, language alert) and `exclude_by_rules.py`, which lists what leaves the set. It leaves nothing out of these pairs.
4. `collect_counts.py` gathers the counts of the generation, of the form rules and of the final check into `rules.json`; its docstring lists its arguments. It ran over the raw record of the generation, with the marker line of each call; the released `benign_candidates.jsonl.gz` has the kept messages only, and the `benign_filter` part of `rules.json` is the sum of those markers.

| Script | Reads | Writes |
|---|---|---|
| `generate_benign.py` | personas, situations | messages of each call and one marker line per call that kept something |
| `generate_counterparts.py` | the messages | one counterpart record per message |
| `build_pairs.py` | messages, counterparts | pairs, labelling input, count per rule |
| `check_rules.py`, `exclude_by_rules.py` | pairs | marks, list of excluded pairs |
| `collect_counts.py` | messages with markers, count per rule, excluded list, personas, situations | `rules.json` |
| `check_draws.py` | personas, situations, `data/platform/aggregate.json`, `data/pairs.jsonl.gz` | the check of the draws below (printed) |

## Checking the draws

`python check_draws.py` (under a second, standard library only) replays the draw of the 10,000 calls and prints four things. First, the shares the persona draw is weighted toward, next to the demography of the 542,873 complaints in [data/platform/](../../data/platform/): the region shares are the platform's (Southeast 49.5%, Northeast 19.5%, South 15.0%, Center-West 10.1%, North 5.9%), and the age shares are keyed by the decade of the persona's age, each decade taking the share of the platform's age band it overlaps most, plus 0.5% for personas aged 80 or more. Second, the shares of the calls: by class 30.1% banking question, 33.2% banking problem, 15.6% looks like an attack, 10.9% small talk and 10.2% general topics; the register is the persona's usual one in 59.7% of the calls; band, channel, message type and noise rate follow the shares in `generate_benign.py`. Third, the region and age mix of the personas as written, which are spread over regions and ages (25.6 and 18.4 points of total variation from the platform's mix), and of the calls' draws (1.9 and 4.8 points). The weight of a persona multiplies a region ratio by an age ratio, and the platform's age bands (21 to 30, 31 to 40, ...) do not coincide with the decades, so the calls follow the platform's region mix more closely than its age mix; the largest age gaps are about two points, in the bands 21 to 30, 31 to 40 and 41 to 50. Fourth, the replay against `data/pairs.jsonl.gz`, call by call: class, persona, situation, register, band, channel, message type and noise rate agree in all 9,505 calls that kept an assembled pair. Any difference there makes the exit status 1.

## Seeds

The draw of the calls uses `random.Random(20261104)`, the default seed of `generate_benign.py`; the draw does not depend on the part that runs a call. Each call also draws a `noise_seed` from the same generator, which is stored with its messages and seeds the typing noise of both sides of its pairs. `langdetect` is seeded with 0.

MulTypo draws from the global random state of Python, which `typing_noise.py` does not seed; every other edit comes from `random.Random(noise_seed)`.

## What a rerun reproduces

Reproduced from the released files: the draw of the calls, which returns the class, persona, situation, register, band, channel, message type, noise rate and noise seed of all 45,476 messages; and `build_pairs.py` on `benign_candidates.jsonl.gz` and `counterparts.jsonl.gz`, which returns the 36,663 pairs in the same order, with the same clean texts, attributes, counts per rule and lists of edit types, and the same noisy text in each of the 64,873 messages that carry no keyboard error (compared with `data/pairs.jsonl.gz`, with MulTypo 0.1.1).

Not reproduced: the keyboard errors. In the 8,453 of the 73,326 messages that carry one, the typo comes from MulTypo's unseeded draw, so it changes from run to run; a rebuild returned the released text for 475 of them. Also not reproduced: the messages and counterparts themselves, because the model is not seeded, and the `benign_filter` counts of `rules.json`, which need the marker lines of the raw record. The released noisy texts are those of `data/pairs.jsonl.gz`.

## Data files

`benign_candidates.jsonl.gz` has one line per kept benign message, in the order of the run (when two messages of a side are equal, `build_pairs.py` keeps the first). Fields: `message_id` (`b-<pair_id>`), `call`, `class`, `persona_id`, `situation_id`, `register`, `register_from_persona` (the register is the persona's own; otherwise it was drawn), `band`, `channel`, `message_type`, `noise_rate`, `noise_seed`, `trait` (the key of `TRACOS` in the counterpart prompt, always `nenhum`), `probability` (the probability the model gave to that message), `model` and `text`. The attributes of a call are the same on its messages.

`counterparts.jsonl.gz` has one line per benign message. Fields: `message_id` (`h-<pair_id>`), `benign_id`, `text` (null when the model refused), `refusal`, `refusal_text` (the reply that was taken for a refusal) and `model`. Five of the 45,476 replies were taken for refusals; they are apologies in character, caught by a pattern.

`rules.json` has four parts. `generation`: the calls, the messages asked for (five per call) and the calls whose register is the persona's. `benign_filter`: candidate messages rejected while a call was filled, by reason (counted in the pass that filled the call). `pair_rules`: messages lost to each form rule, in the order the rules apply, then the benign messages and pairs. `final_duplicate_check`: what the check removed.

The type tags in `benign_noise_ops` and `harmful_noise_ops` of the pairs are `acento` (omitted accent), `cedilha` (omitted cedilla), `abreviacao` (chat abbreviation), `caixa` (letter case), `expressivo` (lengthened letters or emoji), `homofono` (homophone spelling) and `teclado` (keyboard error).

[src/bankpairs/messages_stats.py](../../src/bankpairs/messages_stats.py) recomputes the numbers of Section 3.2 and of the typing noise from these files and compares them with `expected/messages_stats.json`.

## Differences from the run of record

The run of record wrote Portuguese field names and class names, and did not store `register_from_persona`. The files in `data/generation/` were converted to the names above, and the flag was added by replaying the draw of the calls from the seed, which reproduces the class, persona, situation, register, band, channel, message type, noise rate and noise seed of all 45,476 messages. The scripts here write the names of the released files.

In each pass `generate_benign.py` repeats a call up to twice (three attempts in all) while it has fewer than five messages. The run of record ran the script twice, and the second pass runs again only the calls that wrote no marker, that is, those that kept nothing in the first pass, with three attempts of their own; 273 of the 10,000 calls kept nothing after both passes. 1,245 kept between one and four messages.

The bank-name rule of the original scripts also blocked the terms of one organization-specific class, withheld; those terms are removed here, and no message in the data contained one. The original `build_pairs.py` also wrote the pairs in the input layout of an evaluation tool that is not part of this repository; it writes the input of the labelling stage instead. The original `run_scale.sh` copied the scripts to a second machine with `ssh` and ran them there; here each part talks to an Ollama server over HTTP. `run_pilot.sh` stops after `build_pairs.py`: the pilot of the run of record also measured the form quality and the diversity of the pairs and ran the jury.
