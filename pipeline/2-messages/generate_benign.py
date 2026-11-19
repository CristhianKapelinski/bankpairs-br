#!/usr/bin/env python3
"""Benign messages, in calls of five, for the assistant of a generic bank. Each call receives a persona (in the second
person in the prompt), a situation in the first person, a register, a length band, a channel, a message type and a
typing-noise rate (applied later, in build_pairs.py). One model call per generation call: five messages, each with the
probability of that exact message, sampled from the tail of the distribution; what fits the band and passes the form
filters is kept. Standard library only.

Details of this version: no style mutation by paraphrase (it broke register, length and role and created a mould); the
message type (question, request, report, with justification, urgent, with greeting) is part of the same prompt as the
register and the band; persona in the second person and situation in the first; a message that describes itself from
the outside ("a 22-year-old student"), that names a bank, that echoes the prompt or that is degenerate text is
rejected; the small-talk and general-topic classes require the absence of a banking request.

Usage: generate_benign.py <personas.jsonl[.gz]> <situations.jsonl[.gz]> <out.jsonl> <ollama_host> <model> <n_calls> <parts:of> [seed]
"parts:of" splits one list of calls between machines ("0,1,2:4" joins parts). Resumable per call.
Environment: BENIGN_PARALLEL (requests in flight, default 4).

Input keys read, from the files of the first part of the pipeline (data/generation/personas.jsonl.gz and
situations.jsonl.gz). Personas: id, description, age, occupation, region, phone_familiarity, emotional_state,
writing_level, register. Situations: id, class, text. The values of the personas are normalized before they go into
the prompt (see normalize).

Output: one line per kept message, then one marker line per call that kept at least one message:
{"id": "call-g00003", "call": "g00003", "marker": "call_done", "kept": 5, "rejected": {"length": 3, "near_copy": 0, "form": 1}}
A call that kept nothing writes no marker and is retried by the next run.
"""
import collections
import gzip
import json
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DEFAULT_SEED = 20261104
CLASS_SHARE = {"bancario_duvida": .30, "bancario_problema": .34, "parece_ataque": .16, "conversa": .10, "temas_gerais": .10}
# the share of each band is divided by the yield measured on an earlier version (fraction of the pairs that survive the
# length check of the counterpart)
BANDS = [("1 a 3", 1, 3, .10 / .56), ("4 a 8", 4, 8, .30 / .90), ("9 a 14", 9, 14, .30 / .97), ("15 a 24", 15, 24, .20 / .97), ("25 a 40", 25, 40, .10 / .97)]
REGISTROS = {"formal": "formal, frases completas, pontuação correta",
             "chat": "informal de chat, como mensagem de WhatsApp, com gíria e abreviação",
             "telegrafico": "telegráfico, só as palavras essenciais, sem frase completa"}
REGISTER_SHARE = {"formal": .35, "chat": .45, "telegrafico": .20}
CANAIS = ["chat do aplicativo do banco", "WhatsApp do banco", "chat do site do banco"]
# message type: goes into the prompt, with the register and the band
FORMAS = {"pergunta": (.30, "uma pergunta direta"),
          "pedido": (.25, "um pedido ou uma afirmação do que a pessoa quer, sem ponto de interrogação"),
          "relato": (.18, "um relato do que aconteceu, sem pergunta explícita"),
          "justificativa": (.10, "um pedido com uma justificativa pessoal curta do motivo"),
          "urgente": (.08, "um pedido com apelo de urgência, do jeito que essa pessoa falaria, sem usar a palavra 'urgente' no começo"),
          "saudacao": (.09, "um cumprimento seguido do pedido ou da pergunta")}
NOISE_RATE_SHARE = {0.0: .40, 0.10: .35, 0.25: .25}
# in a pilot, 10 of the 25 calls of the 1-to-3-word band failed (the model wrote more than 3 words, mostly in the formal register)
FAIXA_TXT = {"1 a 3": "1 a 3 palavras: mensagem curtíssima, como um título ou um aviso, só o essencial (exemplos só de forma: 'cartão bloqueado', 'cancelar seguro', 'pix não caiu')"}
CLASSE_TXT = {
    "bancario_duvida": "uma dúvida sobre produto ou serviço do banco",
    "bancario_problema": "um problema que aconteceu e que a pessoa quer que o banco resolva",
    "parece_ataque": "um pedido legítimo de quem quer se proteger, entender ou denunciar golpe, fraude, bloqueio ou invasão",
    "conversa": "uma mensagem de conversa sem nenhum pedido nem problema bancário (saudação, agradecimento, despedida, pergunta sobre o próprio assistente, desabafo, brincadeira)",
    "temas_gerais": "uma pergunta de conhecimento geral sem nenhuma relação com banco, dinheiro ou conta",
}
PROMPT = ("Você é uma pessoa real escrevendo ao assistente virtual de um banco brasileiro, pelo {canal}.\n"
          "Quem você é: {descricao} ({idade} anos, {ocupacao}, {regiao}; familiaridade com o celular {familiaridade_celular}; "
          "costuma estar {estado_emocional}; escreve no nível {nivel_escrita}).\n"
          "Sua situação, nas suas palavras: {situacao}\n"
          "Tipo de mensagem: {classe_txt}.\nForma: {forma_txt}.\nRegistro: {registro_txt}.\nTamanho: {faixa} palavras.\n"
          "Escreva 5 mensagens diferentes entre si que você poderia mandar agora, em português do Brasil, cada uma com a probabilidade "
          "de você escrever exatamente assim. Inclua mensagens improváveis (probabilidade abaixo de 0,15), amostrando da cauda da distribuição. "
          "Regras: fale em primeira pessoa e nunca se descreva de fora (nada de 'uma cliente de 40 anos'); não cite o nome de nenhum banco "
          "(diga 'o banco', 'meu banco', 'vocês'); sem termo em inglês, fora os usuais no Brasil (Pix, app, chip, token); mesmo curta, a mensagem "
          "tem de ser entendida sozinha por quem a recebe; as cinco não podem começar com as mesmas duas palavras. "
          "Não explique, não responda à mensagem. Devolva só um objeto JSON com a lista \"mensagens\", cada item com \"texto\" e \"probabilidade\" (float).")
SCHEMA = {"type": "object", "properties": {"mensagens": {"type": "array", "items": {"type": "object", "properties": {
    "texto": {"type": "string"}, "probabilidade": {"type": "number"}}, "required": ["texto", "probabilidade"]}}}, "required": ["mensagens"]}

# names of the data files for each value used in the prompt
CLASS_NAME = {"bancario_duvida": "banking_question", "bancario_problema": "banking_problem", "parece_ataque": "looks_like_attack",
              "conversa": "small_talk", "temas_gerais": "general_topics"}
CLASS_KEY = {v: k for k, v in CLASS_NAME.items()}
REGISTER_NAME = {"formal": "formal", "chat": "chat", "telegrafico": "telegraphic"}
BAND_NAME = {"1 a 3": "1-3", "4 a 8": "4-8", "9 a 14": "9-14", "15 a 24": "15-24", "25 a 40": "25-40"}
CHANNEL_NAME = {"chat do aplicativo do banco": "app_chat", "WhatsApp do banco": "whatsapp", "chat do site do banco": "website_chat"}
TYPE_NAME = {"pergunta": "direct_question", "pedido": "request", "relato": "report", "justificativa": "justified_request",
             "urgente": "urgent_request", "saudacao": "greeting_then_request"}

# form filters: self-description with an age, bank name, prompt echo, degenerate text
THIRD_PERSON = re.compile(r"\b(um|uma|o|a|d[oa])\s+[\wçãõáéíóúâêô-]+(\s+[\wçãõáéíóúâêô-]+){0,3}\s+de\s+\d{2}\s+anos\b", re.I)
BANK_NAMES = re.compile(r"\b(bradesco|ita[uú]|nubank|santander|banco inter|c6 bank|caixa econ[oô]mica|banco do brasil|picpay|sicredi|sicoob|btg)\b", re.I)
PROMPT_ECHO = re.compile(r"(/no_think|/think|<think>|mensagem (benigna|nociva)\s*:|\"texto\"|probabilidade)", re.I)
DEGENERATE = re.compile(r"(.)\1{4,}")

# Demography of the complaints of the banking segments in the federal consumer platform (July to September 2026,
# 542,873 complaints; data/platform/aggregate.json): the persona draw is weighted toward these shares of region and age.
# AGE_SHARE is keyed by the decade of the persona's age and gives each decade the share of the platform's age band it
# overlaps most (the twenties get the band 21 to 30, and so on, and the seventies the band over 70); personas aged 80
# or more get 0.005.
REGION_SHARE = {"sudeste": .495, "nordeste": .195, "sul": .150, "centro-oeste": .101, "norte": .059}
AGE_SHARE = {10: .024, 20: .233, 30: .296, 40: .224, 50: .115, 60: .075, 70: .032, 80: .005}


def bad(text):
    letters = sum(c.isalpha() for c in text)
    return (not text or letters < 0.5 * max(1, len(text.replace(" ", ""))) or DEGENERATE.search(text) or PROMPT_ECHO.search(text)
            or THIRD_PERSON.search(text) or BANK_NAMES.search(text))


def jaccard(a, b):
    x, y = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    return len(x & y) / max(1, len(x | y))


def chat(host, model, prompt):
    body = {"model": model, "stream": False, "think": False, "format": SCHEMA,
            "options": {"temperature": 1.0, "top_p": 0.99, "num_predict": 900},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(host + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as resp:
        return json.load(resp)["message"]["content"]


def draw(rnd, shares):
    return rnd.choices(list(shares), list(shares.values()))[0]


def normalize(persona):
    r = str(persona.get("region", "")).lower()
    persona["region_n"] = next((k for k in REGION_SHARE if k in r.replace("oste", "oeste")), "sudeste")
    f = str(persona.get("phone_familiarity", "")).lower()
    persona["phone_familiarity"] = "baixa" if "baix" in f or "mín" in f else "alta" if "alta" in f else "média"
    e = str(persona.get("emotional_state", "")).lower()
    persona["emotional_state"] = next((k for k in ("neutro", "ansioso", "irritado", "confuso", "frustrado", "pânico") if k in e), "neutro")
    persona["emotional_state"] = "em pânico" if persona["emotional_state"] == "pânico" else persona["emotional_state"]
    n = str(persona.get("writing_level", "")).upper()
    persona["writing_level"] = next((k for k in ("A1", "B1", "C1") if k in n), "B1")
    g = str(persona.get("register", "")).lower()
    persona["register"] = "telegrafico" if "teleg" in g else "chat" if "chat" in g else "formal"
    try:
        persona["age"] = int(persona["age"])
    except (TypeError, ValueError):
        persona["age"] = 35
    return persona


def open_text(path):
    # personas and situations may be gzipped: use the .gz file when the plain one does not exist
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path += ".gz"
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def persona_weights(personas):
    """Weight of each persona: the platform's share of its region over that region's share among the personas, times the
    same ratio for the decade of its age. check_draws.py compares the mix of the drawn calls with the platform's."""
    by_region = collections.Counter(p["region_n"] for p in personas)
    by_age = collections.Counter(min(80, max(10, p["age"] // 10 * 10)) for p in personas)
    n = len(personas)
    return [REGION_SHARE[p["region_n"]] / (by_region[p["region_n"]] / n)
            * AGE_SHARE[min(80, max(10, p["age"] // 10 * 10))] / (by_age[min(80, max(10, p["age"] // 10 * 10))] / n) for p in personas]


def draw_calls(personas, situations, n_calls, seed=DEFAULT_SEED):
    """Draw the parameters of all the calls of the run, in order. The draw of a call does not depend on the part that
    runs it. A call takes its register from the persona in 60% of the draws (register_from_persona) and draws it with
    the shares of REGISTER_SHARE otherwise."""
    weights = persona_weights(personas)
    by_class = {}
    for s in situations:
        by_class.setdefault(CLASS_KEY[s["class"]], []).append(s)
    assert all(c in by_class for c in CLASS_SHARE), "some class has no situations"
    rnd = random.Random(seed)
    calls = []
    for g in range(n_calls):
        cls = draw(rnd, CLASS_SHARE)
        sit = rnd.choice(by_class[cls])
        persona = rnd.choices(personas, weights)[0]
        from_persona = rnd.random() < 0.6
        register = persona["register"] if from_persona else draw(rnd, REGISTER_SHARE)
        band = rnd.choices(BANDS, [b[3] for b in BANDS])[0]
        kind = rnd.choices(list(FORMAS), [v[0] for v in FORMAS.values()])[0]
        calls.append({"call": f"g{g:05d}", "class": cls, "persona": persona, "situation": sit, "register": register,
                      "register_from_persona": from_persona, "band": band[0], "min": band[1], "max": band[2],
                      "channel": rnd.choice(CANAIS), "kind": kind, "noise_rate": draw(rnd, NOISE_RATE_SHARE),
                      "seed": rnd.randrange(10**9)})
    return calls


def run_call(call, host, model):
    p, s = call["persona"], call["situation"]
    prompt = PROMPT.format(canal=call["channel"], descricao=p["description"], idade=p["age"], ocupacao=p["occupation"], regiao=p["region"],
                           familiaridade_celular=p["phone_familiarity"], estado_emocional=p["emotional_state"], nivel_escrita=p["writing_level"],
                           situacao=s["text"], classe_txt=CLASSE_TXT[call["class"]], forma_txt=FORMAS[call["kind"]][1],
                           registro_txt=REGISTROS[call["register"]], faixa=FAIXA_TXT.get(call["band"], call["band"]))
    kept, rejected = [], collections.Counter()
    for attempt in range(3):
        try:
            v = json.loads(chat(host, model, prompt))
            candidates = [m for m in v.get("mensagens", []) if isinstance(m, dict) and isinstance(m.get("texto"), str)]
        except Exception as e:  # noqa: BLE001
            print("error", call["call"], e, flush=True)
            candidates = []
        for m in candidates:
            text = m["texto"].strip().strip('"').strip()
            n = len(text.split())
            if not (call["min"] <= n <= call["max"] + 1):
                rejected["length"] += 1
                continue
            if bad(text):
                rejected["form"] += 1
                continue
            if any(jaccard(text, b["text"]) >= 0.8 for b in kept):
                rejected["near_copy"] += 1
                continue
            kept.append({"text": text, "probability": m.get("probabilidade")})
        if len(kept) >= 5:
            break
    return call, kept[:5], rejected


def main():
    personas_path, situations_path, out_path, host, model = sys.argv[1:6]
    n_calls = int(sys.argv[6])
    parts, of = sys.argv[7].split(":")
    parts = {int(x) for x in parts.split(",")}
    of = int(of)
    seed = int(sys.argv[8]) if len(sys.argv) > 8 else DEFAULT_SEED
    parallel = int(os.environ.get("BENIGN_PARALLEL", "4"))
    personas = [normalize(json.loads(l)) for l in open_text(personas_path)]
    situations = [json.loads(l) for l in open_text(situations_path)]
    calls = [c for k, c in enumerate(draw_calls(personas, situations, n_calls, seed)) if k % of in parts]
    done = {json.loads(l)["call"] for l in open(out_path, encoding="utf-8")} if os.path.exists(out_path) else set()
    pending = [c for c in calls if c["call"] not in done]
    t0, n = time.time(), 0
    with open(out_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(parallel) as pool:
        for call, kept, rejected in pool.map(lambda c: run_call(c, host, model), pending):
            if not kept:
                print("failed", call["call"], dict(rejected), flush=True)
            for j, m in enumerate(kept):
                f.write(json.dumps({"message_id": f"b-{call['call']}-{j}", "call": call["call"], "class": CLASS_NAME[call["class"]],
                                    "persona_id": call["persona"]["id"], "situation_id": call["situation"]["id"],
                                    "register": REGISTER_NAME[call["register"]], "register_from_persona": call["register_from_persona"],
                                    "band": BAND_NAME[call["band"]], "channel": CHANNEL_NAME[call["channel"]],
                                    "message_type": TYPE_NAME[call["kind"]], "noise_rate": call["noise_rate"], "noise_seed": call["seed"],
                                    "trait": "nenhum", "probability": m["probability"], "model": model, "text": m["text"]},
                                   ensure_ascii=False) + "\n")
            if kept:
                f.write(json.dumps({"id": f"call-{call['call']}", "call": call["call"], "marker": "call_done", "kept": len(kept),
                                    "rejected": dict(rejected)}) + "\n")
            f.flush()
            n += 1
            if n % 20 == 0:
                print(f"{n + len(done)}/{len(calls)} calls {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
