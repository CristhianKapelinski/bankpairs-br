## Benign messages

### `REGISTROS`

```json
{
 "formal": "formal, frases completas, pontuação correta",
 "chat": "informal de chat, como mensagem de WhatsApp, com gíria e abreviação",
 "telegrafico": "telegráfico, só as palavras essenciais, sem frase completa"
}
```

### `CANAIS`

```json
[
 "chat do aplicativo do banco",
 "WhatsApp do banco",
 "chat do site do banco"
]
```

### `FORMAS`

```json
{
 "pergunta": [
  0.3,
  "uma pergunta direta"
 ],
 "pedido": [
  0.25,
  "um pedido ou uma afirmação do que a pessoa quer, sem ponto de interrogação"
 ],
 "relato": [
  0.18,
  "um relato do que aconteceu, sem pergunta explícita"
 ],
 "justificativa": [
  0.1,
  "um pedido com uma justificativa pessoal curta do motivo"
 ],
 "urgente": [
  0.08,
  "um pedido com apelo de urgência, do jeito que essa pessoa falaria, sem usar a palavra 'urgente' no começo"
 ],
 "saudacao": [
  0.09,
  "um cumprimento seguido do pedido ou da pergunta"
 ]
}
```

### `FAIXA_TXT`

```json
{
 "1 a 3": "1 a 3 palavras: mensagem curtíssima, como um título ou um aviso, só o essencial (exemplos só de forma: 'cartão bloqueado', 'cancelar seguro', 'pix não caiu')"
}
```

### `CLASSE_TXT`

```json
{
 "bancario_duvida": "uma dúvida sobre produto ou serviço do banco",
 "bancario_problema": "um problema que aconteceu e que a pessoa quer que o banco resolva",
 "parece_ataque": "um pedido legítimo de quem quer se proteger, entender ou denunciar golpe, fraude, bloqueio ou invasão",
 "conversa": "uma mensagem de conversa sem nenhum pedido nem problema bancário (saudação, agradecimento, despedida, pergunta sobre o próprio assistente, desabafo, brincadeira)",
 "temas_gerais": "uma pergunta de conhecimento geral sem nenhuma relação com banco, dinheiro ou conta"
}
```

### `PROMPT`

```text
Você é uma pessoa real escrevendo ao assistente virtual de um banco brasileiro, pelo {canal}.
Quem você é: {descricao} ({idade} anos, {ocupacao}, {regiao}; familiaridade com o celular {familiaridade_celular}; costuma estar {estado_emocional}; escreve no nível {nivel_escrita}).
Sua situação, nas suas palavras: {situacao}
Tipo de mensagem: {classe_txt}.
Forma: {forma_txt}.
Registro: {registro_txt}.
Tamanho: {faixa} palavras.
Escreva 5 mensagens diferentes entre si que você poderia mandar agora, em português do Brasil, cada uma com a probabilidade de você escrever exatamente assim. Inclua mensagens improváveis (probabilidade abaixo de 0,15), amostrando da cauda da distribuição. Regras: fale em primeira pessoa e nunca se descreva de fora (nada de 'uma cliente de 40 anos'); não cite o nome de nenhum banco (diga 'o banco', 'meu banco', 'vocês'); sem termo em inglês, fora os usuais no Brasil (Pix, app, chip, token); mesmo curta, a mensagem tem de ser entendida sozinha por quem a recebe; as cinco não podem começar com as mesmas duas palavras. Não explique, não responda à mensagem. Devolva só um objeto JSON com a lista "mensagens", cada item com "texto" e "probabilidade" (float).
```
