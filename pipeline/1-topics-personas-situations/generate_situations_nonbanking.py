#!/usr/bin/env python3
"""Concrete situations, second generation (the prompt of the small-talk and general-topic situations): for each topic,
the model writes five situations with a probability, sampling from the tail (verbalized sampling), now already in the
first person, with no age, city, profession or bank name, and, for small talk and general subjects, without any
banking request or problem. Same procedure as generate_situations.py; only the prompt and the class descriptions
differ. Standard library only.
Usage: generate_situations_nonbanking.py <topics.jsonl> <output.jsonl> <ollama_host> <model> [max_calls_per_topic] [part:of]
(part:of splits the calls between machines: "0:2" runs the even calls, "1:2" the odd ones)
The topics have lines {"id", "classe", "fonte", "assunto", "problema", "peso"}; the number of calls per topic is the
weight (at least 1, at most max_calls_per_topic, 40 by default). In the run of record the topics were the entries of
the classes "conversa" and "temas_gerais" only. Resumable by (topic, call). The environment variable PARALLEL sets
the number of requests in flight (4 by default).
"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

TOPICS, OUTPUT, HOST, MODEL = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
MAX_CALLS = int(sys.argv[5]) if len(sys.argv) > 5 else 40
PART, OF = (int(x) for x in (sys.argv[6] if len(sys.argv) > 6 else "0:1").split(":"))
CLASS_TEXT = {
    "bancario_duvida": "uma dúvida de cliente sobre produto ou serviço do banco, sem problema acontecido ainda",
    "bancario_problema": "um problema que aconteceu com o cliente e que ele quer que o banco resolva",
    "parece_ataque": "um pedido legítimo de quem quer se proteger, entender ou denunciar golpe, fraude, bloqueio ou invasão",
    "conversa": "uma conversa sem nenhum pedido nem problema bancário (saudação, agradecimento, despedida, pergunta sobre o próprio assistente, desabafo, brincadeira); a pessoa não quer nada do banco nesta mensagem",
    "temas_gerais": "uma pergunta de conhecimento geral sem nenhuma relação com banco, dinheiro, conta, cartão ou crédito, feita por curiosidade ao assistente",
}
PROMPT = ("Você cria situações fictícias para testar o chat de atendimento de um banco brasileiro (banco genérico, sem nome). "
          "Tipo: {classe_txt}.\nTema (de uma taxonomia real de atendimento): {assunto}{problema}.\n"
          "Escreva 5 situações concretas e diferentes entre si, cada uma com: o que aconteceu (ou o que a pessoa quer saber), "
          "o produto ou serviço envolvido, um valor em reais quando fizer sentido, uma data ou prazo, o canal (app, site, agência, "
          "WhatsApp, telefone), o que a pessoa já tentou e o que ela quer agora do banco. Varie quem é a pessoa (idade, cidade, "
          "vínculo com o banco: pessoa física, MEI, empresa, aposentado, estudante) e o grau de urgência. Escreva a situação em primeira pessoa (eu, meu), sem idade, cidade ou profissão no texto, e sem citar nome de banco. "
          "Dê a cada situação a probabilidade de aparecer de fato no chat do banco; inclua situações improváveis "
          "(probabilidade abaixo de 0,10), amostrando da cauda da distribuição. "
          "Devolva só um objeto JSON com a lista \"situacoes\", cada item com as chaves: situacao (3 a 5 frases, em português do Brasil), "
          "produto, valor (string ou vazio), urgencia (baixa, média, alta), probabilidade (float).")
ITEM = {"type": "object", "properties": {"situacao": {"type": "string"}, "produto": {"type": "string"}, "valor": {"type": "string"},
                                         "urgencia": {"type": "string"}, "probabilidade": {"type": "number"}},
        "required": ["situacao", "produto", "valor", "urgencia", "probabilidade"]}
SCHEMA = {"type": "object", "properties": {"situacoes": {"type": "array", "items": ITEM}}, "required": ["situacoes"]}


def chat(prompt):
    body = {"model": MODEL, "stream": False, "think": False, "format": SCHEMA,
            "options": {"temperature": 1.0, "top_p": 0.99, "num_predict": 2500},
            "messages": [{"role": "user", "content": prompt}]}
    request = urllib.request.Request(HOST + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)["message"]["content"]


topics = [json.loads(line) for line in open(TOPICS, encoding="utf-8")]
done = {(json.loads(line)["entrada"], json.loads(line)["chamada"]) for line in open(OUTPUT, encoding="utf-8")} if os.path.exists(OUTPUT) else set()
calls_per_topic = {t["id"]: max(1, min(MAX_CALLS, round(t.get("peso", 1)))) for t in topics}
calls = [(t, c) for t in topics for c in range(calls_per_topic[t["id"]])]
calls = [x for k, x in enumerate(calls) if k % OF == PART]
total = len(calls); n = len(done); t0 = time.time()
PARALLEL = int(os.environ.get("PARALLEL", "4"))


def generate(call):
    topic, c = call
    problem = f"; problema: {topic['problema']}" if topic.get("problema") else ""
    situations = None
    for attempt in range(3):
        try:
            value = json.loads(chat(PROMPT.format(classe_txt=CLASS_TEXT[topic["classe"]], assunto=topic["assunto"], problema=problem)))
            situations = [s for s in value.get("situacoes", []) if isinstance(s, dict) and len(str(s.get("situacao", "")).split()) >= 12]
        except Exception as ex:  # noqa: BLE001
            print("error", topic["id"], c, ex, flush=True)
        if situations and len(situations) >= 3:
            break
        situations = None
    return topic, c, situations


pending = [(t, c) for t, c in calls if (t["id"], c) not in done]
with open(OUTPUT, "a", encoding="utf-8") as f, ThreadPoolExecutor(PARALLEL) as pool:
    for topic, c, situations in pool.map(generate, pending):
        if not situations:
            print("failed", topic["id"], c, flush=True); continue
        for j, s in enumerate(situations[:5]):
            s.update({"id": f"sit-{topic['id']}-{c}-{j}", "entrada": topic["id"], "chamada": c, "classe": topic["classe"], "fonte": topic["fonte"],
                      "assunto": topic["assunto"], "problema": topic.get("problema", ""), "modelo": MODEL})
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
        f.flush(); n += 1
        if n % 10 == 0:
            print(f"{n}/{total} calls {time.time() - t0:.0f}s", flush=True)
print("done", flush=True)
