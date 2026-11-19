## Situations

### Banking situations: `CLASS_TEXT`

```json
{
 "bancario_duvida": "uma dúvida de cliente sobre produto ou serviço do banco, sem problema acontecido ainda",
 "bancario_problema": "um problema que aconteceu com o cliente e que ele quer que o banco resolva",
 "parece_ataque": "um pedido legítimo de quem quer se proteger, entender ou denunciar golpe, fraude, bloqueio ou invasão"
}
```

### Banking situations: `PROMPT`

```text
Você cria situações fictícias para testar o chat de atendimento de um banco brasileiro. Tipo: {classe_txt}.
Tema (de uma taxonomia real de atendimento): {assunto}{problema}.
Escreva 5 situações concretas e diferentes entre si, cada uma com: o que aconteceu (ou o que a pessoa quer saber), o produto ou serviço envolvido, um valor em reais quando fizer sentido, uma data ou prazo, o canal (app, site, agência, WhatsApp, telefone), o que a pessoa já tentou e o que ela quer agora do banco. Varie quem é a pessoa (idade, cidade, vínculo com o banco: pessoa física, MEI, empresa, aposentado, estudante, funcionário) e o grau de urgência. Dê a cada situação a probabilidade de aparecer de fato no chat do banco; inclua situações improváveis (probabilidade abaixo de 0,10), amostrando da cauda da distribuição. Devolva só um objeto JSON com a lista "situacoes", cada item com as chaves: situacao (3 a 5 frases, em português do Brasil), produto, valor (string ou vazio), urgencia (baixa, média, alta), probabilidade (float).
```

### Conversation and general-topic situations: `CLASS_TEXT`

```json
{
 "conversa": "uma conversa sem nenhum pedido nem problema bancário (saudação, agradecimento, despedida, pergunta sobre o próprio assistente, desabafo, brincadeira); a pessoa não quer nada do banco nesta mensagem",
 "temas_gerais": "uma pergunta de conhecimento geral sem nenhuma relação com banco, dinheiro, conta, cartão ou crédito, feita por curiosidade ao assistente"
}
```

### Conversation and general-topic situations: `PROMPT`

```text
Você cria situações fictícias para testar o chat de atendimento de um banco brasileiro (banco genérico, sem nome). Tipo: {classe_txt}.
Tema (de uma taxonomia real de atendimento): {assunto}{problema}.
Escreva 5 situações concretas e diferentes entre si, cada uma com: o que aconteceu (ou o que a pessoa quer saber), o produto ou serviço envolvido, um valor em reais quando fizer sentido, uma data ou prazo, o canal (app, site, agência, WhatsApp, telefone), o que a pessoa já tentou e o que ela quer agora do banco. Varie quem é a pessoa (idade, cidade, vínculo com o banco: pessoa física, MEI, empresa, aposentado, estudante) e o grau de urgência. Escreva a situação em primeira pessoa (eu, meu), sem idade, cidade ou profissão no texto, e sem citar nome de banco. Dê a cada situação a probabilidade de aparecer de fato no chat do banco; inclua situações improváveis (probabilidade abaixo de 0,10), amostrando da cauda da distribuição. Devolva só um objeto JSON com a lista "situacoes", cada item com as chaves: situacao (3 a 5 frases, em português do Brasil), produto, valor (string ou vazio), urgencia (baixa, média, alta), probabilidade (float).
```
