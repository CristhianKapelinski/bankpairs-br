# Consumidor.gov.br open data, July to September 2026

The three zips are unmodified copies of the open-data files of Consumidor.gov.br, the federal consumer complaint platform of Brazil, managed by the National Consumer Secretariat (Secretaria Nacional do Consumidor) of the Ministry of Justice. Each holds one semicolon-separated UTF-8 CSV with the complaints closed in one month (`finalizadas_2026-07.csv`, `-08` and `-09`), one row per complaint: region, state, city, sex and age band of the consumer, closing date, response time, company, market segment, area, subject, problem group, problem, how the product was bought, whether the consumer contacted the company first, whether the company answered, status, and the consumer's rating. The files carry no complaint text.

BankPairs-BR uses only the counts of the two market segments whose name starts with "Bancos" (banks, lenders and card issuers, and the credit bureaus): 542,873 of the 1,184,729 complaints. `aggregate.json` holds those counts, by subject, problem group, problem, triple of the three, and demographics; it is the output of [aggregate_complaints.py](../../pipeline/1-topics-personas-situations/aggregate_complaints.py), which reads the zips without extracting them, and `data/generation/complaint_triples.jsonl.gz` holds its 1,317 triples.

| Month closed | Publication id | SHA-256 of the zip |
|---|---|---|
| July 2026 | 20260800000010911 | `dca314d3925ab78abb23767e478b839d2d31606c28b31b903f88b07cd4290872` |
| August 2026 | 20260900000010980 | `f21f7cf222507df335eae3f20a46fae6c34e5c66cf8ad27a4852b668e4967c50` |
| September 2026 | 20261000000011035 | `6ab18defffa6fed60a2bcd43298abb6a3a34f34f968e2e0f54d71d3e2d04de95` |

Source: https://www.consumidor.gov.br/pages/dadosabertos/externo/; each file is at `https://www.consumidor.gov.br/pages/publicacao/externo/<publication id>/download`.

Terms: the platform publishes these files as open data of the Brazilian federal executive branch. Under its open-data policy (Decree 8,777 of 11 May 2016, https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2016/decreto/d8777.htm), open data are released under an open license that allows their free use, consumption and cross-referencing, limited to crediting the authorship or the source (art. 2, III), with unrestricted permission to reuse them (art. 3, IV). The files are redistributed unchanged, crediting the source above. These terms apply to the three zips, not to the rest of the repository, whose data license is in [DATA_LICENSE](../../DATA_LICENSE).
