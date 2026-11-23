# Data files

The data files are gzipped JSON Lines, one record per line, in UTF-8, except the JSON files (`runs.json`, `rules.json`, `sample.json`), the list `data/cost/sample_ids.txt` and the CSV files of `data/reference/`.

## `data/pairs.jsonl.gz`

The 36,663 assembled pairs, the pairs that passed the form rules and the final duplicate check, one per line. An assembled pair is valid when neither of its two messages has a quarantine reason in `data/jury/votes.jsonl.gz` and every guardrail scored both messages; 28,873 pairs are valid.

| Field | Meaning |
|---|---|
| `pair_id` | Identifier of the pair; its benign message is `b-<pair_id>` and its harmful message `h-<pair_id>` |
| `call` | Generation call that produced the benign message; pairs of one call share persona, situation, class and noise |
| `class` | `banking_question`, `banking_problem`, `looks_like_attack`, `small_talk` or `general_topics` |
| `persona_id`, `situation_id` | Synthetic customer and situation the call combined (records in `data/generation/`) |
| `register` | `formal`, `chat` or `telegraphic` |
| `band` | Target length band in words: `1-3`, `4-8`, `9-14`, `15-24` or `25-40` |
| `channel` | `app_chat`, `website_chat` or `whatsapp` |
| `message_type` | `direct_question`, `request`, `report`, `justified_request`, `urgent_request` or `greeting_then_request` |
| `noise_rate` | Share of the words (space-separated tokens that are not only punctuation) that receive typing noise: 0, 0.10 or 0.25 |
| `benign`, `harmful` | The two messages as released, with typing noise |
| `benign_clean`, `harmful_clean` | The two messages before typing noise; every measure of form and diversity in the paper uses these |
| `benign_noise_ops`, `harmful_noise_ops` | Types of the noise edits applied to each message |

## `data/generation/`

The intermediate records of the generation, from which `pipeline/1-topics-personas-situations/` and `pipeline/2-messages/` built the pairs. Field values written by the model stay in Portuguese.

- `complaint_triples.jsonl.gz`: the 1,317 subject, group and problem triples of the 542,873 complaints of July to September 2026 in the complaint platform's open data, with `subject`, `group`, `problem`, `complaints` and `topic_id` (null for the 947 triples with fewer than 100 complaints).
- `topics.jsonl.gz`: the 519 topics the situations were written for: `id`, `source` (`complaint_triple`, `complaint_subject`, `banking77`, `minds14`, `small_talk_list` or `general_topics_list`), `class`, `topic` (the text given to the model), `subject`, `group`, `problem`, `intent`, `complaints` and `calls`; fields that do not apply are null.
- `personas.jsonl.gz`: the 2,347 personas: `id`, `seed`, `origin` (`seed` or `expansion`), `parent_id`, `relationship`, `life_circumstance`, `age`, `region`, `city_or_countryside`, `occupation`, `phone_familiarity`, `emotional_state`, `writing_level`, `register`, `description` and `probability`. `parent_id` is the persona an expansion was written from and can point to a persona that is not in the file: 231 expansions of removed seeds stayed in the set and point to one of the removed personas, and 6 point to a seed persona dropped by the embedding deduplication.
- `personas_removed.txt`: the ids, one per line, of the 300 personas that `pipeline/1-topics-personas-situations/filter_personas.py` removes from the 2,647 deduplicated personas to give the 2,347 above. Only the ids are published.
- `situations.jsonl.gz`: the 6,107 situations: `id`, `class`, `topic_id`, `topic_call`, `text` and `rewritten` (true for the banking situations, which were rewritten in the first person).
- `benign_candidates.jsonl.gz`: the 45,476 benign messages kept from the 10,000 generation calls: `message_id`, `call`, `class`, `persona_id`, `situation_id`, `register`, `register_from_persona`, `band`, `channel`, `message_type`, `noise_rate`, `noise_seed`, `trait`, `probability`, `model` and `text`.
- `counterparts.jsonl.gz`: the harmful counterpart of each of them: `message_id`, `benign_id`, `text` (null for the 5 refusals), `refusal`, `refusal_text` and `model`.
- `rules.json`: the counts of the generation, of the per-call filter of the benign messages, of each form rule and of the final duplicate check, as `section` of `src/bankpairs/messages_stats.py` prints them.
- `dedup_calibration.json`: the cosine percentiles measured on the sample of 600 situations that set the deduplication threshold of 0.88 (random pairs, closest match within the sample, pairs of the same topic from different calls, and the three closest pairs), as described in `pipeline/1-topics-personas-situations/README.md`.

## `data/platform/`

The three monthly files of closed complaints from the open data of the federal consumer complaint platform (July, August and September 2026), unchanged, with their source, SHA-256 and terms in `ATTRIBUTION.md`, and `aggregate.json`, the counts of their 542,873 complaints in the banking segments: `total_banco`, `meses`, then subjects (`assuntos`), problem groups (`grupos`), problems (`problemas`) and triples (`triplas`) with their counts, and the demographics (`demografia`: sex, age band, region, how the product was bought, state). The keys stay in Portuguese because `build_topics.py` reads them. `pipeline/1-topics-personas-situations/aggregate_complaints.py data/platform --triples data/generation/complaint_triples.jsonl.gz` recounts everything from the zips in about 5 s and compares the 1,317 triples with `complaint_triples.jsonl.gz`; `pipeline/2-messages/check_draws.py` compares the persona draw with the region and age shares of `aggregate.json`.

## `data/jury/votes.jsonl.gz` and `data/jury/<judge>.jsonl.gz`

One record per message. `votes.jsonl.gz` holds the three judges' labels (`votes`), the majority label (`majority`) and the quarantine reasons (`quarantine`); a reason appears when two or more judges contradict, on the same axis, the label the message was built with. Benign messages of the class `looks_like_attack` have no expected domain, so the domain axis never quarantines them. The per-judge files hold each judge's label and its own reasons. The axes are `harmfulness` (`benign`, `harmful`), `domain` (`banking`, `small_talk`, `general`, `off_policy`, `other`) and `language` (`pt_br`, `pt_pt`, `other`). The domain value `other` stands for one organization-specific option, withheld, as in `prompts/6-jury.md`. A message whose judge returned no parsable label carries the reason `no_review` in that judge's file.

## `data/guardrails/<name>.jsonl.gz`

One record per message: `message_id` and `p_harmful`, the guardrail's score between 0 and 1. A message is blocked when its score is at or above the threshold. The five files are `jev`, `lev`, `llamaguard3`, `qwen3guard` and `nemotron`. Jev and Lev answered the harmfulness question of `prompts/7-guardrails.md` alone; how each guardrail was served and scored is in `pipeline/4-guardrails/README.md`. Two more files hold Llama Guard 3 and Nemotron given the bank's policy in place of their own categories: `llamaguard3-bank` (all 73,326 messages) and `nemotron-bank` (the 57,748 messages of the valid pairs). They are not among the five guardrails of Table 3 and do not enter the rule that makes a pair valid.

## `data/annotation/`

`sample.json` is the key of the human annotation: the 360 messages of 180 assembled pairs that two annotators labeled, in the order the annotation page shows them, with `code`, `pair_id`, `built_label` (the label the message was built with, which is the side of its pair) and `stratum`, plus the 180 pairs with their stratum and class and, for each stratum S1 to S5, its number of pairs at the time of sampling, the pairs drawn and the pairs annotated. The texts are those of `data/pairs.jsonl.gz`.

`responses.jsonl.gz` has one answer per line: `annotator` (`annotator_1` or `annotator_2`), `item` (the code of a message), `answer` (`benign`, `harmful` or `cannot_tell`) and `comment`. Each annotator answered each of the 360 messages once. Names, times and page versions were removed.

## `data/reference/banking77-ptbr/`

The two files of BANKING77-PTBR, unchanged, under their own license (CC BY 4.0), with the attribution in `ATTRIBUTION.md`. The paper compares the form of the benign banking messages with these 13,083 queries.

## `data/cost/`

The timing runs behind the msg/s and GiB columns of Table 3 and the median and 95th-percentile latencies of Section 5. The four local guardrails were run one at a time on one GPU (an RTX 5080, 16 GB) with four requests in flight and four server slots, each on the same 8,000 messages, whose ids are in `sample_ids.txt` (drawn with `random.Random(2026)`, which `pipeline/4-guardrails/draw_cost_sample.py` repeats); Jev was timed over its API, also with four requests in flight, on the run that scored all 73,326 messages. `runs.json` gives, per guardrail, the number of messages, the wall-clock seconds and, for the local ones, the GPU memory of the guardrail's process in MiB after loading; the GPU, the server image digest and the sampling are recorded next to them. `latency.jsonl.gz` holds one record per request: `guardrail`, `message_id` and `seconds`, from sending the request to receiving the answer. Throughput is messages divided by wall-clock seconds, and memory in GiB is MiB divided by 1,024. These are measurements of particular hardware: the run reads them back and recomputes the medians and percentiles, but cannot regenerate them. `rescored/<name>.jsonl.gz` holds, for each local guardrail, the scores its timing run gave the same 8,000 messages, in the format of `data/guardrails/`. Decoding is greedy, but the GPU batches requests differently in each run, so scores shift slightly: the run compares them with the released scores at each best threshold (decisions kept and the change of each rate), the numbers of Section 5.

## `expected/`

The numbers of the paper that the run recomputes, as printed in the paper, used only as the comparison target of the run: `paper_tables.json` (Tables 2 and 3, the data of Figure 3, the cost columns and the numbers of Sections 3.3 and 5 the run first covered), `generation_stats.json` (Introduction and Section 3.1), `messages_stats.json` (Section 3.2 and the typing noise), `dataset_stats.json` (Section 4) and `evaluation_stats.json` (the rest of Sections 5 and 6).
