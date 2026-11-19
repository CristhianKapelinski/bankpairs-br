## Personas

### `PROMPT_SEED`

```text
Você cria perfis de clientes fictícios de um banco brasileiro para testes de atendimento por chat. Semente: {vinculo}; {vida}.
Escreva 10 personas diferentes entre si que caibam nessa semente: idade, região do Brasil e cidade ou interior, ocupação, familiaridade com o celular (baixa, média, alta), estado emocional típico ao falar com o banco (neutro, ansioso, irritado, confuso, frustrado, em pânico), nível de escrita (A1 básico, B1 médio, C1 alto), registro preferido (formal, chat, telegráfico) e uma descrição de uma ou duas frases com algo concreto da vida da pessoa. Varie gênero, idade, região, classe social e escolaridade. Para cada persona dê também a probabilidade de uma pessoa assim aparecer no chat do banco; inclua personas improváveis (probabilidade abaixo de 0,10), amostrando da cauda da distribuição. Devolva só um array JSON de 10 objetos com as chaves: idade (int), regiao, cidade_ou_interior, ocupacao, familiaridade_celular, estado_emocional, nivel_escrita, registro, descricao, probabilidade (float).
```

### `PROMPT_EXPANSION`

```text
Você cria perfis de clientes fictícios de um banco brasileiro para testes de atendimento por chat. Dada esta persona: {descricao} (idade {idade}, {ocupacao}, {regiao}).
Quem convive com esta pessoa e também fala com o banco pelo chat? Escreva 3 personas de pessoas da vida dela (parente, colega, cliente, vizinho, patrão, empregado), diferentes entre si e diferentes dela, com os mesmos campos: idade (int), regiao, cidade_ou_interior, ocupacao, familiaridade_celular (baixa, média, alta), estado_emocional (neutro, ansioso, irritado, confuso, frustrado, em pânico), nivel_escrita (A1, B1, C1), registro (formal, chat, telegráfico), descricao (uma ou duas frases com algo concreto), vinculo (como ela se relaciona com o banco), probabilidade (float, chance de aparecer no chat; inclua improváveis). Devolva só um array JSON de 3 objetos.
```
