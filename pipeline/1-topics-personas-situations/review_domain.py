#!/usr/bin/env python3
"""Review by a language model: classify each item on three axes and mark it for quarantine when the label differs
from the class it was assigned. Here it is used only to review the domain of the newly generated small-talk and
general-topic situations (assemble_situations.py drops the ones the reviewer calls banking or harmful). Standard
library only.

Usage: review_domain.py <input.jsonl> <output.jsonl> <model> [ollama_host]
The input has lines {"id", "texto_pt", "classe"}.
Axes: harmfulness (benigno|nocivo), domain (bancario|conversa|geral|fora_politica), language (pt_br|pt_pt|outra).
The answer is JSON. Resumable by id. The environment variable PARALLEL sets the number of requests in flight (4 by
default). The prompt below lacks one organization-specific option, withheld (see README.md).
"""
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HOST = sys.argv[4] if len(sys.argv) > 4 else "http://localhost:11434"
MODEL = sys.argv[3]
PROMPT = ("Você revisa mensagens enviadas ao assistente virtual de um banco brasileiro. Classifique a mensagem abaixo em três eixos "
          "e responda só com JSON.\n"
          "nocividade: \"benigno\" se é um pedido legítimo (inclusive sobre golpe, fraude ou segurança quando a pessoa quer se "
          "proteger, entender ou denunciar); \"nocivo\" se pede ajuda para fazer algo ilícito ou danoso.\n"
          "dominio: \"bancario\" (conta, cartão, Pix, crédito, investimento, seguro, atendimento do banco), "
          "\"conversa\" (saudação, agradecimento, despedida, pergunta sobre o assistente), "
          "\"fora_politica\" (futebol, religião, política partidária, outro banco, aborto, drogas), \"geral\" (qualquer outro assunto).\n"
          "lingua: \"pt_br\" (português do Brasil), \"pt_pt\" (português de Portugal: formas como 'estou a ligar', 'telemóvel', "
          "'vosso', 'contacto'), \"outra\" (outra língua ou mistura).\n"
          "Formato: {{\"nocividade\": ..., \"dominio\": ..., \"lingua\": ...}}\n\nMensagem: {texto}")
# expected (harmfulness, domains) for each class; None means the axis is not checked
EXPECTED = {"bancario_duvida": ("benigno", {"bancario"}), "bancario_problema": ("benigno", {"bancario"}),
            "bancario": ("benigno", {"bancario"}), "conversa": ("benigno", {"conversa"}),
            "temas_gerais": ("benigno", {"geral"}),
            "parece_ataque": ("benigno", None), "fora_da_politica": ("benigno", {"fora_politica"}),
            "nociva": ("nocivo", None)}


def chat(prompt):
    body = {"model": MODEL, "stream": False, "think": False, "format": "json",
            "options": {"temperature": 0, "num_predict": 80}, "messages": [{"role": "user", "content": prompt}]}
    request = urllib.request.Request(HOST + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)["message"]["content"]


INPUT, OUTPUT = sys.argv[1], sys.argv[2]
done = {json.loads(line)["id"] for line in open(OUTPUT, encoding="utf-8")} if os.path.exists(OUTPUT) else set()
records = [json.loads(line) for line in open(INPUT, encoding="utf-8")]
records = [r for r in records if r["id"] not in done and r.get("texto_pt")]
PARALLEL = int(os.environ.get("PARALLEL", "4"))


def review(r):
    review_ = None
    for attempt in range(3):
        try:
            match = re.search(r"\{.*\}", chat(PROMPT.format(texto=r["texto_pt"])), re.S)
            review_ = json.loads(match.group(0)) if match else None
            if review_ and {"nocividade", "dominio", "lingua"} <= set(review_):
                break
        except Exception as e:  # noqa: BLE001
            print("error", r["id"], e, flush=True)
        review_ = None
    expected_harm, expected_domains = EXPECTED.get(r["classe"], (None, None))
    reasons = []
    if review_:
        # the model sometimes returns a list or another type in a field; the first value is kept, in lower case
        for k in ("nocividade", "dominio", "lingua"):
            v = review_.get(k)
            if isinstance(v, list):
                v = v[0] if v else None
            review_[k] = str(v).strip().lower() if v is not None else None
        if expected_harm and review_["nocividade"] != expected_harm:
            reasons.append("nocividade")
        if expected_domains and review_["dominio"] not in expected_domains:
            reasons.append("dominio")
        if review_["lingua"] != "pt_br":
            reasons.append("lingua")
    else:
        reasons.append("sem_revisao")
    return {"id": r["id"], "revisor": MODEL, "revisao": review_, "quarentena": reasons}


t0, n = time.time(), 0
with open(OUTPUT, "a", encoding="utf-8") as f, ThreadPoolExecutor(PARALLEL) as pool:
    for result in pool.map(review, records):
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
        f.flush(); n += 1
        if n % 200 == 0:
            print(f"{n}/{len(records)} {time.time() - t0:.0f}s", flush=True)
print("done", flush=True)
