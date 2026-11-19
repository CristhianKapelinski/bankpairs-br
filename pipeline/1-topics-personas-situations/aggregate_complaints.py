#!/usr/bin/env python3
"""Aggregate the monthly files of closed complaints from the open data of the federal consumer complaint platform for
the market segments whose name starts with "Bancos" ("Bancos, Financeiras e Administradoras de Cartão", 494,167
complaints, and "Bancos de Dados e Cadastros de Consumidores", the credit bureaus, 48,706): the counts the topics use
(subjects, problem groups, problems, triples (subject, group, problem)) and the demographics (sex, age band, region, how
the product was bought, state). No complaint text is stored, only counts.

Source: https://www.consumidor.gov.br/pages/dadosabertos/externo/ ("Dados abertos" publications, one zip per month,
each with one UTF-8 CSV separated by semicolons). Each publication has a numeric id; the list of ids comes from
https://www.consumidor.gov.br/pages/publicacao/externo/publicacoes.json?indicadorTipoPublicacao=2 and each file from
https://www.consumidor.gov.br/pages/publicacao/externo/<id>/download. The three publications below are the files of the
complaints closed in July, August and September 2026 (542,873 in the two segments). Copies of the three zips, as
published, are in data/platform/. A zip missing from <zip_dir> is downloaded; a zip whose SHA-256 differs from the
published one stops the script. The CSVs are read inside the zips, without extracting them.

Usage: aggregate_complaints.py <zip_dir> [<output.json>] [--triples data/generation/complaint_triples.jsonl.gz]
The output, when given, is the input of build_topics.py; with data/platform as <zip_dir> it is byte for byte
data/platform/aggregate.json. With --triples, every triple counted is compared with that file, and any difference
makes the exit status 1. Standard library only, plus curl to download.
"""
import argparse
import collections
import csv
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile

# month of closing -> (publication id, SHA-256 of the zip as published)
PUBLICATIONS = {
    "2026-07": ("20260800000010911", "dca314d3925ab78abb23767e478b839d2d31606c28b31b903f88b07cd4290872"),
    "2026-08": ("20260900000010980", "f21f7cf222507df335eae3f20a46fae6c34e5c66cf8ad27a4852b668e4967c50"),
    "2026-09": ("20261000000011035", "6ab18defffa6fed60a2bcd43298abb6a3a34f34f968e2e0f54d71d3e2d04de95"),
}
URL = "https://www.consumidor.gov.br/pages/publicacao/externo/{id}/download"
SEGMENT = "Bancos"  # prefix: matches banks, lenders and card issuers and also the credit bureaus ("Bancos de Dados...")
DEMOGRAPHICS = ("Sexo", "Faixa Etária", "Região", "Como Comprou Contratou", "UF")
csv.field_size_limit(10 ** 8)


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def archive(zip_dir: str, month: str, pub_id: str, expected: str) -> str:
    """Path of the zip of one month, downloaded if missing and checked against the published SHA-256."""
    path = os.path.join(zip_dir, f"{pub_id}.zip")
    if not os.path.exists(path):
        os.makedirs(zip_dir, exist_ok=True)
        subprocess.run(["curl", "-s", "-L", "-m", "900", "-o", path, URL.format(id=pub_id)], check=True)
        print("downloaded", month, pub_id, flush=True)
    got = sha256(path)
    if got != expected:
        sys.exit(f"{path}: SHA-256 {got}, but the file published for {month} has {expected}")
    return path


def rows(path: str):
    """The complaints of one zip, as dicts keyed by the CSV header, read without extracting the CSV."""
    with zipfile.ZipFile(path) as zf:
        for name in sorted(n for n in zf.namelist() if n.endswith(".csv")):
            with zf.open(name) as raw:
                yield from csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""), delimiter=";")


def compare_triples(triples: collections.Counter, path: str) -> int:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        published = {(r["subject"], r["group"], r["problem"]): r["complaints"] for r in map(json.loads, f)}
    differ = sum(1 for k in set(triples) | set(published) if triples.get(k) != published.get(k))
    print(f"compared with {path}: {len(published):,} triples there, {differ} differ")
    return differ


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("zip_dir")
    ap.add_argument("output", nargs="?", help="where to write the counts (not written when omitted)")
    ap.add_argument("--triples", help="complaint_triples.jsonl.gz to compare the counted triples with")
    args = ap.parse_args()
    subjects, groups, problems, triples, segments = (collections.Counter() for _ in range(5))
    demographics = {k: collections.Counter() for k in DEMOGRAPHICS}
    total = banking = 0
    for month, (pub_id, expected) in sorted(PUBLICATIONS.items()):
        path = archive(args.zip_dir, month, pub_id, expected)
        read = kept = 0
        closed = collections.Counter()
        for row in rows(path):
            read += 1
            closed[row["Data Finalização"][:7]] += 1
            if not row["Segmento de Mercado"].startswith(SEGMENT):
                continue
            kept += 1
            segments[row["Segmento de Mercado"]] += 1
            subjects[row["Assunto"]] += 1
            groups[row["Grupo Problema"]] += 1
            problems[row["Problema"]] += 1
            triples[(row["Assunto"], row["Grupo Problema"], row["Problema"])] += 1
            for k in DEMOGRAPHICS:
                demographics[k][row[k].strip()] += 1
        total += read
        banking += kept
        print(f"{month}: {pub_id}.zip (SHA-256 as published), {read:,} complaints, closed in "
              f"{', '.join(f'{m} ({c:,})' for m, c in sorted(closed.items()))}; {kept:,} in the banking segments", flush=True)
    print(f"complaints read {total:,}; in the banking segments {banking:,}: "
          + "; ".join(f"{name} {count:,}" for name, count in segments.most_common()))
    frequent = [v for v in triples.values() if v >= 100]
    print(f"triples {len(triples):,}; with 100 or more complaints {len(frequent)}, covering {100 * sum(frequent) / banking:.2f}% of the complaints")

    # the keys are the ones build_topics.py reads
    result = {"total_banco": banking, "meses": sorted(PUBLICATIONS),
              "assuntos": subjects.most_common(), "grupos": groups.most_common(), "problemas": problems.most_common(),
              "triplas": [[list(k), v] for k, v in triples.most_common()],
              "demografia": {k: demographics[k].most_common() for k in DEMOGRAPHICS}}
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=0)
        print("written", args.output)
    if args.triples and compare_triples(triples, args.triples):
        sys.exit(1)


if __name__ == "__main__":
    main()
