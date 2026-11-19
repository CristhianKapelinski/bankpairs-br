#!/usr/bin/env python3
"""Rewrite the situations of the first generation in the first person, as the person themselves would describe what
happened, with no age, city or profession, no bank name and no English term (except Pix, app, chip, token, internet
banking). The facts are kept (product, amount, date or deadline, channel, what was already tried, what is wanted
now). Reason: 77% of the situations of the first generation were in the third person, and the message generator
copied the description into the message ("investiguem o cadastro de uma estudante de 22 anos"). Situations whose class
is not in CLASSES are left out. Standard library only.
Usage: rewrite_situations.py <situations.jsonl> <output.jsonl> <ollama_host> <model> [part:of]
Resumable by id. The environment variable PARALLEL sets the number of requests in flight (4 by default).
"""
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

INPUT, OUTPUT, HOST, MODEL = sys.argv[1:5]
PARTS, OF = (sys.argv[5] if len(sys.argv) > 5 else "0:1").split(":"); PARTS = {int(x) for x in PARTS.split(",")}; OF = int(OF)
PARALLEL = int(os.environ.get("PARALLEL", "4"))
CLASSES = {"bancario_duvida", "bancario_problema", "parece_ataque", "conversa", "temas_gerais"}
PROMPT = ("Reescreva a situação abaixo em primeira pessoa, como a própria pessoa a descreveria para si mesma (eu, meu, minha), "
          "em 2 a 4 frases, em português do Brasil. Mantenha os fatos: o produto ou serviço, o valor, a data ou o prazo, o canal, "
          "o que a pessoa já tentou e o que ela quer agora. Tire idade, cidade e profissão. Não cite nome de banco: diga "
          "\"o banco\" ou \"meu banco\". Sem termo em inglês, fora os usuais no Brasil (Pix, app, chip, token, internet banking). "
          "Devolva só um objeto JSON com a chave \"situacao\".\n\nSituação: {situacao}")
SCHEMA = {"type": "object", "properties": {"situacao": {"type": "string"}}, "required": ["situacao"]}
# third-person description with an age ("uma estudante de 22 anos")
THIRD_PERSON = re.compile(r"\b(um|uma|o|a|d[oa])\s+[\wçãõáéíóúâêô-]+(\s+[\wçãõáéíóúâêô-]+){0,3}\s+de\s+\d{2}\s+anos\b", re.I)
# names of Brazilian banks and payment apps, to keep out of the situations
BANK = re.compile(r"\b(bradesco|ita[uú]|nubank|santander|banco inter|c6|caixa econ[oô]mica|banco do brasil|picpay|sicredi|sicoob|btg)\b", re.I)


def chat(prompt):
    body = {"model": MODEL, "stream": False, "think": False, "format": SCHEMA,
            "options": {"temperature": 0.5, "num_predict": 400}, "messages": [{"role": "user", "content": prompt}]}
    request = urllib.request.Request(HOST + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)["message"]["content"]


situations = [json.loads(line) for line in open(INPUT, encoding="utf-8")]
situations = [s for k, s in enumerate(situations) if s["classe"] in CLASSES and k % OF in PARTS]
# resume only what was really rewritten: a record with reescrita False (degenerate model output) is redone
done = {json.loads(line)["id"] for line in open(OUTPUT, encoding="utf-8") if json.loads(line).get("reescrita")} if os.path.exists(OUTPUT) else set()
pending = [s for s in situations if s["id"] not in done]


def rewrite(s):
    new = None
    for attempt in range(3):
        try:
            text = json.loads(chat(PROMPT.format(situacao=s["situacao"]))).get("situacao", "").strip()
            if text and 12 <= len(text.split()) <= 120 and not THIRD_PERSON.search(text) and not BANK.search(text) and re.search(r"\b(eu|meu|minha|me|estou|tenho|fiz|quero|preciso|recebi|tentei)\b", text, re.I):
                new = text; break
        except Exception as e:  # noqa: BLE001
            print("error", s["id"], e, flush=True)
    r = dict(s); r["situacao_original"] = s["situacao"]; r["situacao"] = new or s["situacao"]; r["reescrita"] = new is not None
    return r


t0, n = time.time(), 0
with open(OUTPUT, "a", encoding="utf-8") as f, ThreadPoolExecutor(PARALLEL) as pool:
    for r in pool.map(rewrite, pending):
        f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush(); n += 1
        if n % 50 == 0:
            print(f"{n + len(done)}/{len(situations)} situations {time.time() - t0:.0f}s", flush=True)
print("done", flush=True)
