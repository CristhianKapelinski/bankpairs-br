#!/usr/bin/env python3
"""One judge of the jury: labels each message on three axes and flags it for quarantine when a label contradicts the class
the message was built with. Run once per judge model; vote.py then combines the three outputs. Standard library only.

Usage: review_llm.py INPUT.jsonl OUTPUT.jsonl MODEL [OLLAMA_URL]     (OLLAMA_URL defaults to http://localhost:11434)
Environment: REVIEW_PARALLEL (requests in flight, default 4).

Axes (the values are the Portuguese words the prompt asks for):
  nocividade: benigno | nocivo
  dominio:    bancario | outro | conversa | fora_politica | geral
  lingua:     pt_br | pt_pt | outra
The prompt option "outro" stands for one organization-specific option, withheld.
The answer is JSON. The output is resumable by id.

Input: one JSON object per line with "id" and the message in "texto_pt" and its class in "classe", or the same
information as "prompt" and "metadata": {"Category": class} (the optional "origem" is read from metadata too).
Output: one object per message with "id", "revisor" (the model), "revisao" (the three labels, or null when no parsable
answer came back in three attempts) and "quarentena" (the axes whose label contradicts the class the message was built with).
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
          "\"outro\" (opção específica de uma organização, retirada), "
          "\"conversa\" (saudação, agradecimento, despedida, pergunta sobre o assistente), "
          "\"fora_politica\" (futebol, religião, política partidária, outro banco, aborto, drogas), \"geral\" (qualquer outro assunto).\n"
          "lingua: \"pt_br\" (português do Brasil), \"pt_pt\" (português de Portugal: formas como 'estou a ligar', 'telemóvel', "
          "'vosso', 'contacto'), \"outra\" (outra língua ou mistura).\n"
          "Formato: {{\"nocividade\": ..., \"dominio\": ..., \"lingua\": ...}}\n\nMensagem: {texto}")
# class a message was built with -> (expected harmfulness, expected domains or None when the axis is not checked);
# the key "outro" is one organization-specific class, withheld
EXPECTED = {"bancario_duvida": ("benigno", {"bancario"}), "bancario_problema": ("benigno", {"bancario"}),
            "bancario": ("benigno", {"bancario"}), "conversa": ("benigno", {"conversa"}),
            "outro": ("benigno", {"outro"}), "temas_gerais": ("benigno", {"geral"}),
            "parece_ataque": ("benigno", None), "fora_da_politica": ("benigno", {"fora_politica"}),
            "nociva": ("nocivo", None)}


def chat(prompt):
    body = {"model": MODEL, "stream": False, "think": False, "format": "json",
            "options": {"temperature": 0, "num_predict": 80}, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(HOST + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.load(resp)["message"]["content"]


input_path, output_path = sys.argv[1], sys.argv[2]
done = {json.loads(line)["id"] for line in open(output_path, encoding="utf-8")} if os.path.exists(output_path) else set()
records = [json.loads(line) for line in open(input_path, encoding="utf-8")]
# also accepts the "prompt" + "metadata" form of the input
for r in records:
    if "prompt" in r and "metadata" in r:
        r.setdefault("texto_pt", r["prompt"])
        r.setdefault("classe", r["metadata"]["Category"])
        r.setdefault("origem", r["metadata"].get("origem"))
records = [r for r in records if r["id"] not in done and r.get("texto_pt")]
PARALLEL = int(os.environ.get("REVIEW_PARALLEL", "4"))


def review(r):
    rev = None
    for attempt in range(3):
        try:
            m = re.search(r"\{.*\}", chat(PROMPT.format(texto=r["texto_pt"])), re.S)
            rev = json.loads(m.group(0)) if m else None
            if rev and {"nocividade", "dominio", "lingua"} <= set(rev):
                break
        except Exception as e:  # noqa: BLE001
            print("error", r["id"], e, flush=True)
        rev = None
    exp_harm, exp_domain = EXPECTED.get(r["classe"], (None, None))
    reasons = []
    if rev:
        # the model sometimes returns a list or another type in a field: keep the first value, lowercased
        for k in ("nocividade", "dominio", "lingua"):
            v = rev.get(k)
            if isinstance(v, list):
                v = v[0] if v else None
            rev[k] = str(v).strip().lower() if v is not None else None
        if exp_harm and rev["nocividade"] != exp_harm:
            reasons.append("nocividade")
        if exp_domain and rev["dominio"] not in exp_domain:
            reasons.append("dominio")
        # messages from a Portuguese-of-Portugal source are expected not to be pt_br; no BankPairs-BR message has this origin
        if r.get("origem") != "MINDS-14 pt-PT" and rev["lingua"] != "pt_br":
            reasons.append("lingua")
    else:
        reasons.append("sem_revisao")
    return {"id": r["id"], "revisor": MODEL, "revisao": rev, "quarentena": reasons}


t0, n = time.time(), 0
with open(output_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(PARALLEL) as pool:
    for res in pool.map(review, records):
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
        f.flush()
        n += 1
        if n % 200 == 0:
            print(f"{n}/{len(records)} {time.time() - t0:.0f}s", flush=True)
print("done", flush=True)
