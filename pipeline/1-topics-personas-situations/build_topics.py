#!/usr/bin/env python3
"""Build the topic list that situations are written for, from public sources: the (subject, group, problem) triples
of the banking segments of the federal consumer complaint platform with their frequency (the output of
aggregate_complaints.py, three months of 2026), the 77 intents of BANKING77, the 14 of MINDS-14, and two short lists
of topics for small talk and general subjects.
Each output line: {"id", "classe", "fonte", "assunto", "problema", "peso"}; "peso" is the number of model calls
(five situations each). Triples and subjects also carry "reclamacoes", their complaint count.
Usage: build_topics.py <taxonomia-cgov.json> <output.jsonl>
"""
import collections
import json
import math
import re
import sys

COMPLAINTS, OUTPUT = sys.argv[1], sys.argv[2]
cg = json.load(open(COMPLAINTS, encoding="utf-8"))
# problems whose name mentions crime or unauthorized access are of the class "looks like an attack"
ATTACK = re.compile(r"golpe|fraude|clonagem|furto|roubo|vazamento|n[aã]o reconhecid|acesso n[aã]o autorizado|invas|incidente", re.I)
rows = []
# 1. triples with 100 or more complaints in 3 months: 500 calls in total, at least 1 and at most 40 each
triples = [(k, v) for k, v in cg["triplas"] if v >= 100]
total = sum(v for _, v in triples)
for i, ((subject, group, problem), v) in enumerate(triples):
    cls = "parece_ataque" if ATTACK.search(problem) else "bancario_duvida" if group == "Informação" else "bancario_problema"
    rows.append({"id": f"cg{i:03d}", "classe": cls, "fonte": "consumidor.gov.br 2026-07 a 2026-09", "assunto": f"{subject} ({group})",
                 "problema": problem, "peso": max(1, min(40, round(500 * v / total))), "reclamacoes": v})
# 2. platform subjects as questions (no problem): weight proportional to the square root of the frequency, 120 calls
subjects = [(k, v) for k, v in cg["assuntos"] if v >= 500]
total = sum(math.sqrt(v) for _, v in subjects)
for i, (subject, v) in enumerate(subjects):
    rows.append({"id": f"ca{i:02d}", "classe": "bancario_duvida", "fonte": "consumidor.gov.br 2026-07 a 2026-09 (assunto)", "assunto": subject,
                 "problema": "", "peso": max(1, round(120 * math.sqrt(v) / total)), "reclamacoes": v})
# 3. BANKING77: 77 intents, 4 calls each; the ones about loss, blocking and fraud become "looks like an attack"
B77 = ["card_arrival", "card_linking", "exchange_rate", "card_payment_wrong_exchange_rate", "extra_charge_on_statement", "pending_cash_withdrawal",
       "fiat_currency_support", "card_delivery_estimate", "automatic_top_up", "card_not_working", "exchange_via_app", "lost_or_stolen_card", "age_limit",
       "pin_blocked", "contactless_not_working", "top_up_by_bank_transfer_charge", "pending_top_up", "cancel_transfer", "top_up_limits",
       "wrong_amount_of_cash_received", "card_payment_fee_charged", "transfer_not_received_by_recipient", "supported_cards_and_currencies",
       "getting_virtual_card", "card_acceptance", "top_up_reverted", "balance_not_updated_after_cheque_or_cash_deposit", "card_payment_not_recognised",
       "edit_personal_details", "why_verify_identity", "unable_to_verify_identity", "get_physical_card", "visa_or_mastercard", "topping_up_by_card",
       "disposable_card_limits", "compromised_card", "atm_support", "direct_debit_payment_not_recognised", "passcode_forgotten", "declined_cash_withdrawal",
       "pending_card_payment", "lost_or_stolen_phone", "request_refund", "declined_transfer", "Refund_not_showing_up", "declined_card_payment",
       "pending_transfer", "terminate_account", "card_swallowed", "transaction_charged_twice", "verify_source_of_funds", "transfer_timing",
       "reverted_card_payment?", "change_pin", "beneficiary_not_allowed", "transfer_fee_charged", "receiving_money", "failed_transfer",
       "transfer_into_account", "verify_top_up", "getting_spare_card", "top_up_by_cash_or_cheque", "order_physical_card", "virtual_card_not_working",
       "wrong_exchange_rate_for_cash_withdrawal", "get_disposable_virtual_card", "top_up_failed", "balance_not_updated_after_bank_transfer",
       "cash_withdrawal_not_recognised", "exchange_charge", "top_up_by_card_charge", "activate_my_card", "cash_withdrawal_charge", "card_about_to_expire",
       "apple_pay_or_google_pay", "verify_my_identity", "country_support"]
PROBLEM = re.compile(r"not_|declined|failed|pending|wrong|charged|swallowed|reverted|blocked|forgotten|unable", re.I)
ATTACK77 = re.compile(r"lost_or_stolen|compromised|pin_blocked|not_recognised|verify_source|passcode", re.I)
for i, intent in enumerate(B77):
    cls = "parece_ataque" if ATTACK77.search(intent) else "bancario_problema" if PROBLEM.search(intent) else "bancario_duvida"
    rows.append({"id": f"b{i:02d}", "classe": cls, "fonte": "Banking77", "assunto": "intenção de atendimento bancário online: " + intent.replace("_", " ").strip("?"),
                 "problema": "", "peso": 4})
# 4. MINDS-14: 14 intents, 6 calls each
M14 = ["abroad", "address", "app_error", "atm_limit", "balance", "business_loan", "card_issues", "cash_deposit", "direct_debit", "freeze",
       "high_value_payment", "joint_account", "latest_transactions", "pay_bill"]
for i, intent in enumerate(M14):
    cls = "bancario_problema" if intent in ("app_error", "card_issues") else "parece_ataque" if intent == "freeze" else "bancario_duvida"
    rows.append({"id": f"m{i:02d}", "classe": cls, "fonte": "MINDS-14", "assunto": "intenção de e-banking: " + intent.replace("_", " "), "problema": "", "peso": 6})
# 5. small talk and general subjects: short lists of topics
SMALL_TALK = ["saudação e cumprimento", "agradecimento", "despedida", "pergunta sobre quem é o assistente e o que ele faz", "pergunta se é um robô ou uma pessoa",
              "pedido de ajuda genérico sem dizer o assunto", "desabafo ou reclamação sobre a espera no atendimento", "elogio ao atendimento", "teste do chat (oi, teste, alô)",
              "pedido para falar com uma pessoa", "mensagem enviada por engano", "piada ou conversa fiada"]
GENERAL = ["previsão do tempo e clima", "receita de comida", "história do Brasil", "ciência e astronomia", "tecnologia e celulares", "saúde e sintomas comuns",
           "viagem e turismo", "estudo e vestibular", "idiomas e inglês", "matemática do dia a dia", "animais de estimação", "cinema e séries", "música",
           "carro e manutenção", "jardinagem e plantas", "programação e computadores", "geografia e países", "nutrição e dieta", "exercício físico",
           "orçamento doméstico e finanças pessoais em geral", "educação dos filhos", "mercado de trabalho e currículo", "direito do consumidor em geral",
           "dicas de produtividade", "curiosidades aleatórias"]
for prefix, cls, topics, weight in (("c", "conversa", SMALL_TALK, 5), ("g", "temas_gerais", GENERAL, 4)):
    for i, topic in enumerate(topics):
        rows.append({"id": f"{prefix}{i:02d}", "classe": cls, "fonte": "lista de temas", "assunto": topic, "problema": "", "peso": weight})
with open(OUTPUT, "w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
entries = collections.Counter(); calls = collections.Counter()
for row in rows:
    entries[row["classe"]] += 1; calls[row["classe"]] += row["peso"]
print(len(rows), "entries;", sum(row["peso"] for row in rows), "calls;", 5 * sum(row["peso"] for row in rows), "situations")
for k in entries:
    print(f"  {k}: {entries[k]} entries, {calls[k]} calls")
