# Topics, personas and situations

The first part of the generation pipeline. It turns public complaint counts and two public intent lists into 519 topics, writes 2,347 synthetic customers (personas) and 6,107 concrete situations, and produces the files in [data/generation/](../../data/generation/). The next stage (benign messages, [prompt 4](../../prompts/4-benign-messages.md)) draws one persona and one situation per generation call.

The scripts are the ones that produced those files, with comments, messages and identifiers translated to English. The prompts, class descriptions, regular expressions, seeds and sampling parameters are unchanged, except for the withheld items listed in the last section. The JSON keys the scripts read and write stay in Portuguese, because the prompts ask the model for those keys.

## Requirements

Python 3.10 or later with `numpy` (only `dedup_embeddings.py` uses it) and `curl` (only `aggregate_complaints.py`, to download a monthly file missing from its directory). An [Ollama](https://ollama.com) server with the models `qwen3:14b` (generation, rewriting and review) and `qwen3-embedding:0.6b` (deduplication and `calibrate_dedup.py`). The three monthly files of the complaint platform are in [data/platform/](../../data/platform/), so no network access is needed for them. The scripts that call Ollama take its address as an argument, e.g. `http://127.0.0.1:11434`; the environment variable `PARALLEL` sets the number of requests in flight (4 by default).

## Order of execution

```bash
H=http://127.0.0.1:11434
# 1. complaint counts from the three monthly files in data/platform/ (about 5 s; a missing file is downloaded)
python aggregate_complaints.py ../../data/platform complaints.json --triples ../../data/generation/complaint_triples.jsonl.gz
# 2. topics
python build_topics.py complaints.json topics.jsonl
# 3. personas: ten per seed plus three per expansion round, three rounds per seed
python generate_personas.py personas-raw.jsonl $H qwen3:14b 140 3 0
python dedup_embeddings.py personas-raw.jsonl personas-dedup.jsonl descricao 0.9 $H
python filter_personas.py personas-dedup.jsonl personas.jsonl
# 4. situations, banking prompt, then embedding deduplication
python generate_situations.py topics.jsonl situations-all.jsonl $H qwen3:14b 40 0:1
python dedup_embeddings.py situations-all.jsonl situations-dedup.jsonl situacao 0.88 $H
# 5. banking situations rewritten in the first person
mkdir -p out
python rewrite_situations.py situations-dedup.jsonl out/situations-rewritten.jsonl $H qwen3:14b
# 6. small-talk and general-topic situations, from the topics of those two classes
grep -E '"classe": "(conversa|temas_gerais)"' topics.jsonl > topics-small-talk-general.jsonl
python generate_situations_nonbanking.py topics-small-talk-general.jsonl out/situations-new.jsonl $H qwen3:14b
# 7. domain review of the new ones, assembly and a second deduplication (0.88, on the rewritten text); writes out/situations.jsonl
OLLAMA_HOST=$H sh prepare_situations.sh .
```

## What each script reads and writes

| Script | Reads | Writes |
|---|---|---|
| `aggregate_complaints.py` | the three monthly files of the complaint platform's open data (July to September 2026) in `data/platform/`, checked against the SHA-256 of the published files | counts of subjects, groups, problems, triples and demographics (`complaints.json`, byte for byte `data/platform/aggregate.json`); no complaint text. With `--triples`, it also compares each triple with `data/generation/complaint_triples.jsonl.gz` |
| `build_topics.py` | `complaints.json`; the BANKING77 and MINDS-14 intent lists and the two topic lists are in the script | `topics.jsonl`, one line per topic with its class and its number of calls |
| `generate_personas.py` | nothing (seeds are in the script) | `personas-raw.jsonl` |
| `dedup_embeddings.py` | a JSON Lines file and the name of the field to compare | the kept items, and `<output>.dup.jsonl` with the dropped ones |
| `calibrate_dedup.py` | the situations as first written (`situations-all.jsonl` of step 4) | the cosine percentiles behind the threshold of 0.88 (see below) |
| `filter_personas.py` | deduplicated personas and `data/generation/personas_removed.txt` (ids, one per line) | the final personas |
| `generate_situations.py` | `topics.jsonl` | five situations per call and topic |
| `rewrite_situations.py` | the deduplicated situations | the same records with `situacao` rewritten in the first person; the text before the rewrite is kept in `situacao_original` and `reescrita` says whether the rewrite was accepted |
| `generate_situations_nonbanking.py` | topics of small talk and general subjects | five situations per call and topic, already in the first person |
| `review_domain.py` | the new situations, as `{id, texto_pt, classe}` | one review per situation (harmfulness, domain, language) |
| `assemble_situations.py` | rewritten situations, new situations and their review | the situations that go to the last deduplication |
| `prepare_situations.sh` | the two situation files above | `out/situations.jsonl` |

The number of generation calls of a topic is its weight. Each of the 370 complaint triples with 100 or more complaints gets round(500 x its count / the sum of the 370 counts) calls, at least 1 and at most 40; because of the minimum of one call the 370 topics add up to 658 calls, not 500. Each of the 21 platform subjects with 500 or more complaints gets round(120 x the square root of its count / the sum of the 21 square roots) calls, at least 1, which adds up to 121 calls, not 120. Each BANKING77 intent gets 4, each MINDS-14 intent 6, each small-talk topic 5 and each general topic 4.

## Which prompt wrote which situations

The banking situations (classes banking question, banking problem and looks like an attack; 5,457 of the 6,107) come from the first prompt, in `generate_situations.py`, and were then rewritten in the first person by `rewrite_situations.py`. The small-talk and general-topic situations (650) come from the second prompt, in `generate_situations_nonbanking.py`, which asks for the first person from the start; those were reviewed for domain and kept only if the reviewer did not call them banking or harmful. Both prompts are in [prompts/2-situations.md](../../prompts/2-situations.md) and the rewrite prompt in [prompts/3-situations-first-person.md](../../prompts/3-situations-first-person.md). The first run also wrote situations for small talk and general topics; they were not used.

## The deduplication threshold

The threshold of 0.88 for the situations was set with `calibrate_dedup.py` on 600 situations as the first prompt wrote them, before any deduplication, drawn with `random.Random(1)`. In that sample, 3,000 random pairs have a median cosine of 0.485 (99th percentile 0.713), the closest match of each situation has a median cosine of 0.756 and a 99th percentile of 0.879, and the threshold is that percentile, rounded; the three closest pairs had cosines of 0.914, 0.911 and 0.879. These numbers are in [data/generation/dedup_calibration.json](../../data/generation/dedup_calibration.json). The situations as first written are not published (see the next section), so the sample itself cannot be drawn again from this repository. The same threshold is used in both deduplications, before and after the rewrite.

## From these files to data/generation

The files in `data/generation/` are the outputs of these scripts, with English keys, English class names and only the fields the later stages use. Class names: `bancario_duvida` is `banking_question`, `bancario_problema` is `banking_problem`, `parece_ataque` is `looks_like_attack`, `conversa` is `small_talk` and `temas_gerais` is `general_topics`. The product, amount, urgency, model probability and pre-rewrite text of each situation are not published. The values of the persona fields (for example `alta`, `neutro`, `B1`) are as the model wrote them, in Portuguese. The generation stage reads the persona fields age, region, occupation, phone familiarity, emotional state, writing level, register and description, and the situation text and class.

## What differs from the scripts that ran

The original scripts also handled one organization-specific class, withheld, in the topics, one organization-specific option, withheld, in the review prompt, and one organization-specific relationship, withheld, among the ten seed relationships of the personas. None of them is part of BankPairs-BR, and their topics, class description, option and seeds are left out here. Four consequences.

`build_topics.py` writes 519 topics, and its ids and lines are identical to the original file without the withheld class. `generate_personas.py` keeps the ten-by-fourteen seed grid and the seed numbers s000 to s139, with `None` in the slot of the withheld relationship, and skips its 14 seeds, so their seed personas cannot be regenerated. The original filter matched two relationships by name; `filter_personas.py` removes the same 300 personas by id, from the list in `data/generation/personas_removed.txt`, and applied to the 2,647 deduplicated personas it gives exactly the 2,347 of `data/generation/personas.jsonl.gz`. The 28 seeds of the two removed relationships have no seed persona in that file, only 231 expansions written from them, which is why all 140 seeds appear there and why `parent_id` can point to a removed persona. The review prompt in `review_domain.py` lacks the withheld option, so it is not the exact text that ran, and its use here is limited to the domain review of the new situations.

Two things were not recorded in the original files. The command that deduplicated the personas is not in any script; `descricao` is the field chosen here, with the threshold of 0.9. The topic file for the second situation prompt is the classes small talk and general topics only, which matches the 800 situations that stage generated before review and deduplication.
