#!/usr/bin/env python3
"""Download the monthly files of closed complaints from the open data of the federal consumer complaint platform and
aggregate, for the market segments whose name starts with "Bancos" ("Bancos, Financeiras e Administradoras de Cartao",
494,167 complaints, and "Bancos de Dados e Cadastros de Consumidores", the credit bureaus, 48,706), the counts the
topics use: subjects, problem groups, problems, triples (subject, group, problem) and demographics (sex, age band,
region, how the product was bought, state). No complaint text is stored, only counts.

Source: https://www.consumidor.gov.br/pages/dadosabertos/externo/ ("Dados abertos" publications, one zip per month,
each with one UTF-8 CSV separated by semicolons). Each publication has a numeric id; the list of ids comes from
https://www.consumidor.gov.br/pages/publicacao/externo/publicacoes.json?indicadorTipoPublicacao=2 and each file from
https://www.consumidor.gov.br/pages/publicacao/externo/<id>/download. The three ids below are the publications of
October, September and August 2026, which hold the data of September, August and July 2026 (542,873 complaints in
the two segments).

Usage: aggregate_complaints.py <work_dir> <output.json>
The work directory receives the zips and the extracted CSVs (about 1 GB); it can be deleted afterwards.
The triples in the output are the rows of data/generation/complaint_triples.jsonl.gz. Standard library only.
"""
import collections
import csv
import glob
import json
import os
import subprocess
import sys
import zipfile

PUBLICATIONS = {"2026-09": "20261000000011035", "2026-08": "20260900000010980", "2026-07": "20260800000010911"}
URL = "https://www.consumidor.gov.br/pages/publicacao/externo/{id}/download"
SEGMENT = "Bancos"  # prefix: matches banks, lenders and card issuers and also the credit bureaus ("Bancos de Dados...")
DEMOGRAPHICS = ("Sexo", "Faixa Etária", "Região", "Como Comprou Contratou", "UF")
csv.field_size_limit(10 ** 8)

WORK_DIR, OUTPUT = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(WORK_DIR, "x"), exist_ok=True)
for month, pub_id in PUBLICATIONS.items():
    archive = os.path.join(WORK_DIR, f"{pub_id}.zip")
    if not os.path.exists(archive):
        subprocess.run(["curl", "-s", "-L", "-m", "900", "-o", archive, URL.format(id=pub_id)], check=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(os.path.join(WORK_DIR, "x"))
    print("downloaded and extracted", month, pub_id, os.path.getsize(archive) // 1_000_000, "MB", flush=True)

subjects, groups, problems, triples = (collections.Counter() for _ in range(4))
demographics = {k: collections.Counter() for k in DEMOGRAPHICS}
total = banking = 0
for path in sorted(glob.glob(os.path.join(WORK_DIR, "x", "*.csv"))):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            total += 1
            if not row["Segmento de Mercado"].startswith(SEGMENT):
                continue
            banking += 1
            subjects[row["Assunto"]] += 1; groups[row["Grupo Problema"]] += 1; problems[row["Problema"]] += 1
            triples[(row["Assunto"], row["Grupo Problema"], row["Problema"])] += 1
            for k in DEMOGRAPHICS:
                demographics[k][row[k].strip()] += 1
print("complaints read", total, "in the banking segments", banking, flush=True)

# the keys are the ones build_topics.py reads
result = {"total_banco": banking, "meses": sorted(PUBLICATIONS),
          "assuntos": subjects.most_common(), "grupos": groups.most_common(), "problemas": problems.most_common(),
          "triplas": [[list(k), v] for k, v in triples.most_common()],
          "demografia": {k: demographics[k].most_common() for k in DEMOGRAPHICS}}
json.dump(result, open(OUTPUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("written", OUTPUT, "| triples", len(triples), "| with 100 or more complaints", sum(1 for v in triples.values() if v >= 100))
