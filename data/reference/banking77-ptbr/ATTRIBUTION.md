# BANKING77-PTBR

`train.csv.gz` and `test.csv` are unmodified copies of BANKING77-PTBR, a Brazilian Portuguese translation of the BANKING77 dataset of customer queries to banking dialogue systems. BankPairs-BR uses them only as a reference for the form of real customer queries (Section 4 of the paper); no message of BankPairs-BR is derived from them.

Source: the Hugging Face dataset `c2d-usp/banking77-pt-br`, https://huggingface.co/datasets/c2d-usp/banking77-pt-br.

License: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/. This license applies to these two files, not to the rest of the repository, whose data license is in [DATA_LICENSE](../../../DATA_LICENSE). The files are redistributed unchanged.

Origin: the dataset's maintainers translated the English queries with GPT models and had researchers who are native speakers revise the translations. The files have the columns `frase` (the query), `rotulo` (the intent), `modelo_tradutor` (the translating model) and `alterado` (a 0 or 1 flag of the dataset). Together they hold 13,085 rows, two of them with an empty `frase`, which leaves the 13,083 queries that the paper uses; the code reads `train.csv.gz` first and then `test.csv`.

Cite the translation as Dimant et al., BANKING77-PTBR, 2025 (the Hugging Face dataset above), and the original English dataset as Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders", NLP4ConvAI Workshop, 2020.
