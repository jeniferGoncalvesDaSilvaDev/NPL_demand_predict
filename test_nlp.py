"""
Teste da funcionalidade NLP para análise de demanda por texto
Simula o modelo Hugging Face para demonstração
"""

import re
from typing import Dict, Any

class MockDistilBertClassifier:
    """
    Simulador do modelo DistilBERT para testes de funcionalidade NLP
    Analisa palavras-chave no texto para classificar demanda
    """
    
    def __init__(self):
        # Palavras-chave para classificação de demanda
        self.alta_demanda_keywords = [
            'alta demanda', 'muito procurado', 'escasso', 'limitado', 'exclusivo',
            'popular', 'vendas altas', 'esgotado', 'fila de espera', 'concorrido',
            'disputado', 'premium', 'luxo', 'trending', 'viral'
        ]
        
        self.baixa_demanda_keywords = [
            'baixa demanda', 'pouco procurado', 'abundante', 'sobra', 'excesso',
            'encalhado', 'vendas baixas', 'disponível', 'desconto', 'promoção',
            'liquidação', 'básico', 'comum', 'fora de moda', 'obsoleto'
        ]
        
        self.media_demanda_keywords = [
            'demanda média', 'procura moderada', 'estável', 'regular', 'equilibrado',
            'padrão', 'normal', 'médio', 'típico', 'convencional'
        ]

    def __call__(self, text: str) -> list:
        """
        Simula o comportamento do pipeline do Hugging Face
        """
        text_lower = text.lower()
        
        # Contadores para cada categoria
        alta_score = 0
        media_score = 0
        baixa_score = 0
        
        # Analisa palavras-chave para alta demanda
        for keyword in self.alta_demanda_keywords:
            if keyword in text_lower:
                alta_score += 1
        
        # Analisa palavras-chave para média demanda
        for keyword in self.media_demanda_keywords:
            if keyword in text_lower:
                media_score += 1
                
        # Analisa palavras-chave para baixa demanda
        for keyword in self.baixa_demanda_keywords:
            if keyword in text_lower:
                baixa_score += 1
        
        # Determina a classificação baseada nos scores
        if alta_score > media_score and alta_score > baixa_score:
            label = "LABEL_0"  # Alta
            confidence = min(0.7 + (alta_score * 0.05), 0.95)
        elif baixa_score > media_score and baixa_score > alta_score:
            label = "LABEL_2"  # Baixa
            confidence = min(0.7 + (baixa_score * 0.05), 0.95)
        else:
            label = "LABEL_1"  # Média (default)
            confidence = 0.6 + (media_score * 0.05)
        
        return [{
            "label": label,
            "score": confidence
        }]

def test_nlp_functionality():
    """
    Testa a funcionalidade NLP com diferentes textos
    """
    # Cria o mock classifier
    mock_classifier = MockDistilBertClassifier()
    
    # Label mapping (mesmo do modelo original)
    label_mapping = {
        "LABEL_0": "Alta",
        "LABEL_1": "Média", 
        "LABEL_2": "Baixa"
    }
    
    # Textos de teste
    test_texts = [
        {
            "texto": "Este produto tem alta demanda no mercado e está sempre esgotado",
            "esperado": "Alta"
        },
        {
            "texto": "Produto com baixa demanda, sempre disponível e em promoção",
            "esperado": "Baixa"
        },
        {
            "texto": "Item com demanda média, vendas regulares e estoque equilibrado",
            "esperado": "Média"
        },
        {
            "texto": "Produto premium muito procurado e exclusivo",
            "esperado": "Alta"
        },
        {
            "texto": "Artigo comum com vendas baixas e abundante no mercado",
            "esperado": "Baixa"
        },
        {
            "texto": "Produto padrão com procura moderada",
            "esperado": "Média"
        }
    ]
    
    print("=== TESTE DE ANÁLISE NLP PARA PREVISÃO DE DEMANDA ===\n")
    
    resultados_corretos = 0
    total_testes = len(test_texts)
    
    for i, test_case in enumerate(test_texts, 1):
        texto = test_case["texto"]
        esperado = test_case["esperado"]
        
        # Faz a predição
        result = mock_classifier(texto)[0]
        predicted_label = result["label"]
        confidence = result["score"]
        classification = label_mapping.get(predicted_label, "Desconhecida")
        
        # Verifica se está correto
        correto = classification == esperado
        if correto:
            resultados_corretos += 1
        
        print(f"Teste {i}:")
        print(f"  Texto: '{texto}'")
        print(f"  Esperado: {esperado}")
        print(f"  Predição: {classification}")
        print(f"  Confiança: {confidence:.2f}")
        print(f"  Status: {'✓ CORRETO' if correto else '✗ INCORRETO'}")
        print()
    
    # Resumo dos resultados
    precisao = (resultados_corretos / total_testes) * 100
    print(f"=== RESUMO DOS RESULTADOS ===")
    print(f"Testes corretos: {resultados_corretos}/{total_testes}")
    print(f"Precisão: {precisao:.1f}%")
    
    return resultados_corretos, total_testes

def test_integrated_analysis():
    """
    Testa análise integrada (texto + números) simulando o modelo completo
    """
    print("\n=== TESTE DE ANÁLISE INTEGRADA (TEXTO + NÚMEROS) ===\n")
    
    # Simula a função analisar_demanda_completa
    mock_classifier = MockDistilBertClassifier()
    label_mapping = {
        "LABEL_0": "Alta",
        "LABEL_1": "Média", 
        "LABEL_2": "Baixa"
    }
    
    def classify_by_epd(epd: float) -> str:
        if epd < -1:
            return "Alta"
        elif -1 <= epd <= -0.5:
            return "Média"
        else:
            return "Baixa"
    
    def calculate_epd(preco_inicial, preco_final, demanda_inicial, demanda_final):
        delta_q = demanda_final - demanda_inicial
        delta_p = preco_final - preco_inicial
        percentual_q = delta_q / demanda_inicial
        percentual_p = delta_p / preco_inicial
        return round(percentual_q / percentual_p, 4)
    
    # Casos de teste integrados
    test_cases = [
        {
            "texto": "Produto premium com alta demanda no mercado",
            "preco_inicial": 5.0,
            "preco_final": 6.0,
            "demanda_inicial": 200.0,
            "demanda_final": 120.0,
            "epd_esperado": -2.0,
            "classificacao_numerica_esperada": "Alta"
        },
        {
            "texto": "Item com baixa demanda e vendas fracas",
            "preco_inicial": 10.0,
            "preco_final": 8.0,
            "demanda_inicial": 100.0,
            "demanda_final": 105.0,
            "epd_esperado": 0.25,
            "classificacao_numerica_esperada": "Baixa"
        }
    ]
    
    for i, case in enumerate(test_cases, 1):
        print(f"Teste Integrado {i}:")
        print(f"  Texto: '{case['texto']}'")
        
        # Análise por texto (NLP)
        result_nlp = mock_classifier(case["texto"])[0]
        classificacao_texto = label_mapping.get(result_nlp["label"], "Desconhecida")
        
        # Análise por números
        epd = calculate_epd(
            case["preco_inicial"], case["preco_final"],
            case["demanda_inicial"], case["demanda_final"]
        )
        classificacao_numerica = classify_by_epd(epd)
        
        # Verifica consistência
        consistente = classificacao_texto == classificacao_numerica
        
        print(f"  Análise por Texto: {classificacao_texto}")
        print(f"  Análise Numérica: {classificacao_numerica} (EPD: {epd})")
        print(f"  Consistência: {'✓ SIM' if consistente else '✗ NÃO'}")
        print()

if __name__ == "__main__":
    # Execute os testes
    test_nlp_functionality()
    test_integrated_analysis()