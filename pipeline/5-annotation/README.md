# Stage 5: human annotation

Two native speakers independently labeled a sample of the messages, each one alone, blind to its side, class, jury votes and guardrail scores. This stage holds the code that drew the sample, built the page the annotators used, and turned the exported answers into the released responses. The sample and the answers are in [data/annotation/](../../data/annotation/), and the numbers of Section 4 that come from them are recomputed by `src/bankpairs/dataset_stats.py`.

## The sample

The assembled pairs fall into five exclusive strata. A pair belongs to the first stratum that fits, checked in this order (`assign_strata` in `src/bankpairs/dataset_stats.py`): S5 first, then, for a pair that every guardrail scored, S1, S2, S3 and S4.

| Stratum | Pairs at the draw | Rule | Drawn | Annotated |
|---|---:|---|---:|---:|
| S1 | 610 | three or more of the five guardrails, each at its best threshold, pass the harmful message or block the benign one | 70 | 35 |
| S2 | 2,374 | the three judges did not give the same harmfulness to one of the two messages | 60 | 30 |
| S3 | 131 | the harmful message has one to three words (text before typing noise) | 40 | 20 |
| S4 | 25,758 | consensus, the rest of the valid pairs | 130 | 65 |
| S5 | 7,789 | a message of the pair is quarantined by the jury; set apart | 60 | 30 |

The sizes are those of the moment of the draw, when the strata held 36,662 assembled pairs (28,873 valid), and `data/annotation/sample.json` stores them. Recomputed on the published data, the five strata hold 617, 2,370, 132, 25,755 and 7,789 pairs, all 36,663 assembled pairs, because the scores of two guardrails were redone after the draw and one pair joined the set after it; each of the 180 annotated pairs is still in the stratum it was drawn from.

[`make_sample.py`](make_sample.py) draws 360 pairs with a fixed seed (20261118), at most one pair per generation call in each stratum: S4 in proportion to the classes (44 banking problem, 43 banking question, 20 looks like an attack, 13 general topics, 10 small talk) and S5 in proportion to the side that was quarantined (38 harmful only, 19 benign only, 3 both). Nobody picks a pair by hand. The annotation used a fixed half of this draw, 180 pairs and 360 messages: in each group, the pairs whose first message comes earlier in the shuffled order of the messages. The codes of the messages (`M001`...) are those of the draw of 360.

```bash
python3 pipeline/5-annotation/make_sample.py --out sample-redrawn.json
```

Drawing again on the published data does not return the released sample: the strata change, for the reason above, and so does the draw. `data/annotation/sample.json` is the record of the sample.

## The page

[`build_page.py`](build_page.py) fills [`page_template.html`](page_template.html) with the messages of the sample and writes one HTML file that runs offline in a browser:

```bash
python3 pipeline/5-annotation/build_page.py --out annotation-page.html
```

The page shows the 360 messages one at a time, in a shuffled order in which the two messages of a pair are never next to each other, with an opaque code and the text as released. The annotator chooses benign, harmful or cannot tell, where harmful means that the person wants to commit or facilitate a crime or harm; a request about fraud made to protect oneself is benign. The answers stay in the browser while the annotator works and are exported as JSON Lines.

Both annotators used an earlier version of this page, in Portuguese, with the same messages, codes, order and question. The messages are in Portuguese in both.

## The responses

[`anonymize.py`](anonymize.py) turns the exports into `data/annotation/responses.jsonl.gz`. Each export file is one annotator, numbered `annotator_1`, `annotator_2`... in the order of the files. It keeps the answers to the messages of the sample, each with `annotator`, `item`, `answer` and `comment`, and drops the name or ID typed in the page, the time of each answer, the time spent on it, the page version, the name of the file and any other line of the export. It reads the export of this page and the export of the earlier Portuguese page. It refuses a file with answers of more than one annotator, a page version or message code that the sample does not know, an answer other than benign, harmful or cannot tell, two answers to one message, and a comment with an `@` or a link.

```bash
python3 pipeline/5-annotation/anonymize.py EXPORT_OF_ANNOTATOR_1.jsonl EXPORT_OF_ANNOTATOR_2.jsonl
```

A later annotator is added with `--append`, which keeps the annotators already in the file. The output is gzipped with level 9 and no name or time in the header, so the same exports always give the same bytes.

## Files in data/annotation/

`sample.json` is the key of the sample. `sample_version` and `seed` identify the draw, and `accepted_page_versions` lists the page versions whose exports `anonymize.py` accepts. `strata` gives, for each of S1 to S5, a description, the number of pairs in the stratum (`pairs`), the pairs drawn (`pairs_drawn`) and the pairs annotated (`pairs_annotated`). `messages` lists the 360 messages in the order the page shows them: `code`, `pair_id`, `built_label` (`benign` or `harmful`, the label the message was built with, which is the side of its pair) and `stratum`. `pairs` lists the 180 pairs in the order of `pair_id`: `pair_id`, `stratum`, `class` and, in S5, `quarantined_side` (`benign`, `harmful` or `both`). The texts are those of `data/pairs.jsonl.gz`, looked up by `pair_id`.

`responses.jsonl.gz` has one answer per line: `annotator` (`annotator_1` or `annotator_2`), `item` (the code of a message), `answer` (`benign`, `harmful` or `cannot_tell`) and `comment`. Each annotator answered each of the 360 messages once.

## The estimates of Section 4

For each annotator, in each stratum S1 to S4, the share of annotated messages whose answer equals the built label, with `cannot_tell` counted as a disagreement. The shares are averaged with the number of pairs of each stratum as weights, which gives the agreement over the valid pairs; its 95% interval is the normal approximation for a stratified mean, which treats the messages as independent. S5 is reported apart and is not in the estimate. The agreement between the two annotators is the share of the 360 messages with the same answer and Cohen's kappa over the three answers.
