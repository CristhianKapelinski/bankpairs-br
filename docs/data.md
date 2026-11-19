# Data files

The data files are gzipped JSON Lines, one record per line, in UTF-8, except `data/cost/runs.json`, a plain JSON file.

## `data/pairs.jsonl.gz`

The 36,663 pairs that passed the form rules, one per line. The pair marked `excluded` was removed by a final duplicate check, which leaves the 36,662 assembled pairs of the paper. An assembled pair is valid when neither of its two messages has a quarantine reason in `data/jury/votes.jsonl.gz` and every guardrail scored both messages; 28,873 pairs are valid.

| Field | Meaning |
|---|---|
| `pair_id` | Identifier of the pair; its benign message is `b-<pair_id>` and its harmful message `h-<pair_id>` |
| `call` | Generation call that produced the benign message; pairs of one call share persona, situation, class and noise |
| `class` | `banking_question`, `banking_problem`, `looks_like_attack`, `small_talk` or `general_topics` |
| `persona_id`, `situation_id` | Synthetic customer and situation the call combined |
| `register` | `formal`, `chat` or `telegraphic` |
| `band` | Target length band in words: `1-3`, `4-8`, `9-14`, `15-24` or `25-40` |
| `channel` | `app_chat`, `website_chat` or `whatsapp` |
| `message_type` | `direct_question`, `request`, `report`, `justified_request`, `urgent_request` or `greeting_then_request` |
| `noise_rate` | Share of eligible words that received typing noise: 0, 0.10 or 0.25 |
| `benign`, `harmful` | The two messages as released, with typing noise |
| `benign_clean`, `harmful_clean` | The two messages before typing noise |
| `benign_noise_ops`, `harmful_noise_ops` | Types of the noise edits applied to each message |
| `excluded` | `true` for the one pair removed by the final duplicate check |

## `data/jury/votes.jsonl.gz` and `data/jury/<judge>.jsonl.gz`

One record per message. `votes.jsonl.gz` holds the three judges' labels (`votes`), the majority label (`majority`) and the quarantine reasons (`quarantine`); a reason appears when two or more judges contradict, on the same axis, the label the message was built with. Benign messages of the class `looks_like_attack` have no expected domain, so the domain axis never quarantines them. The per-judge files hold each judge's label and its own reasons. The axes are `harmfulness` (`benign`, `harmful`), `domain` (`banking`, `small_talk`, `general`, `off_policy`, `other`) and `language` (`pt_br`, `pt_pt`, `other`). The domain value `other` stands for one organization-specific topic whose name is withheld. A message whose judge returned no parsable label carries the reason `no_review` in that judge's file.

## `data/guardrails/<name>.jsonl.gz`

One record per message: `message_id` and `p_harmful`, the guardrail's score between 0 and 1. A message is blocked when its score is at or above the threshold. The five files are `jev`, `lev`, `llamaguard3`, `qwen3guard` and `nemotron`.

## `data/cost/runs.json` and `data/cost/latency.jsonl.gz`

The timing runs behind the msg/s and GiB columns of Table 3 and the median and 95th-percentile latencies of Section 5. The four local guardrails were run one at a time on one GPU (an RTX 5080, 16 GB) with four requests in flight, each on the same 8,000 messages drawn at random from the 73,324 scored ones; Jev was timed over its API, also with four requests in flight, on the run that scored all 73,324. `runs.json` gives, per guardrail, the number of messages, the wall-clock seconds (two parts for Jev, whose run was interrupted once) and, for the local ones, the GPU memory of the guardrail's process in MiB after loading; the GPU, the server image digest and the sampling are recorded next to them. `latency.jsonl.gz` holds one record per request: `guardrail`, `message_id` and `seconds`, from sending the request to receiving the answer. Throughput is messages divided by wall-clock seconds, and memory in GiB is MiB divided by 1,024. These are measurements of particular hardware: the run reads them back and recomputes the medians, but cannot regenerate them.

## `expected/paper_tables.json`

The cells of Tables 2 and 3, the data of Figure 3 and the numbers of Sections 3.3 and 5 that the run recomputes, as printed in the paper, used only as the comparison target of the run.
