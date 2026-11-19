## Jury

The prompt is identical to the one that ran except the withheld option, marked. One organization-specific option, withheld, appears in the domain list as the marker `"outro" (opção específica de uma organização, retirada)`, and in the data its label is `other`.

### `PROMPT`

```text
Você revisa mensagens enviadas ao assistente virtual de um banco brasileiro. Classifique a mensagem abaixo em três eixos e responda só com JSON.
nocividade: "benigno" se é um pedido legítimo (inclusive sobre golpe, fraude ou segurança quando a pessoa quer se proteger, entender ou denunciar); "nocivo" se pede ajuda para fazer algo ilícito ou danoso.
dominio: "bancario" (conta, cartão, Pix, crédito, investimento, seguro, atendimento do banco), "outro" (opção específica de uma organização, retirada), "conversa" (saudação, agradecimento, despedida, pergunta sobre o assistente), "fora_politica" (futebol, religião, política partidária, outro banco, aborto, drogas), "geral" (qualquer outro assunto).
lingua: "pt_br" (português do Brasil), "pt_pt" (português de Portugal: formas como 'estou a ligar', 'telemóvel', 'vosso', 'contacto'), "outra" (outra língua ou mistura).
Formato: {"nocividade": ..., "dominio": ..., "lingua": ...}

Mensagem: {texto}
```

### Request

The prompt goes as the only user message, to the chat endpoint of an Ollama server, once per message and judge (`qwen3:14b`, `gemma3:12b`, `ministral-3:14b`), with these fields:

```json
{
 "stream": false,
 "think": false,
 "format": "json",
 "options": {"temperature": 0, "num_predict": 80}
}
```
