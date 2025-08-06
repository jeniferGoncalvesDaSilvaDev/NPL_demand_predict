# NPL_demand_predict

## API de Análise de Elasticidade de Demanda

Esta é uma API REST construída com FastAPI que combina análise de texto via NLP (usando DistilBERT) com cálculos matemáticos de elasticidade de preço da demanda.

### Funcionalidades

- **Análise por Texto**: Classifica demanda (Alta/Média/Baixa) a partir de descrições textuais usando modelo DistilBERT
- **Análise Numérica**: Calcula elasticidade de preço da demanda usando fórmulas econômicas
- **Análise Integrada**: Combina as duas abordagens e verifica consistência entre os resultados

### Estrutura do Projeto

```
├── main.py          # API FastAPI com endpoints REST
├── modelo.py        # Lógica de negócio (NLP + cálculos matemáticos)
├── test.py          # Testes unitários (17 casos de teste)
├── replit.md        # Documentação técnica e arquitetura
└── README.md        # Este arquivo
```

### Instalação

```bash
pip install -r dependencies.txt
```

Ou instale individualmente:
```bash
pip install fastapi uvicorn pydantic transformers torch pytest requests
```

### Uso

1. **Iniciar o servidor:**
```bash
python main.py
```

2. **Endpoints disponíveis:**
- `GET /` - Informações da API
- `GET /health` - Status de saúde
- `POST /predict/text` - Análise por texto
- `POST /calculate/elasticity` - Cálculo de elasticidade
- `POST /analyze/combined` - Análise integrada

3. **Executar testes:**
```bash
python -m pytest test.py -v
```

### Exemplos de Uso

**Análise por Texto:**
```json
POST /predict/text
{
    "text": "Produto premium com alta demanda no mercado"
}
```

**Cálculo de Elasticidade:**
```json
POST /calculate/elasticity
{
    "preco_inicial": 10.0,
    "preco_final": 12.0,
    "demanda_inicial": 100.0,
    "demanda_final": 80.0
}
```

**Análise Integrada:**
```json
POST /analyze/combined
{
    "text": "Produto exclusivo muito procurado",
    "preco_inicial": 5.0,
    "preco_final": 6.0,
    "demanda_inicial": 200.0,
    "demanda_final": 120.0
}
```

### Tecnologias Utilizadas

- **FastAPI**: Framework web para APIs REST
- **Hugging Face Transformers**: Modelo DistilBERT para NLP
- **Pydantic**: Validação de dados
- **Pytest**: Framework de testes
- **Uvicorn**: Servidor ASGI

### Status dos Testes

✅ 17 testes unitários passando  
✅ Cobertura completa das funcionalidades  
✅ Testes de integração incluídos  
