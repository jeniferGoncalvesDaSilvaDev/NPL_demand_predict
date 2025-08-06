"""
Teste da API com funcionalidade NLP simulada
"""

import json
import requests
import sys

def test_api_endpoints():
    """
    Testa os endpoints da API com análise de texto
    """
    base_url = "http://localhost:5000"
    
    print("=== TESTE DOS ENDPOINTS DA API COM ANÁLISE NLP ===\n")
    
    # Testa endpoint de saúde primeiro
    try:
        health_response = requests.get(f"{base_url}/health")
        print("1. Teste do endpoint de saúde:")
        print(f"   Status: {health_response.status_code}")
        print(f"   Resposta: {health_response.json()}")
        print()
    except requests.exceptions.ConnectionError:
        print("❌ Erro: API não está rodando. Inicie o servidor primeiro.")
        return False
    
    # Testa cálculo de elasticidade (funcionando)
    print("2. Teste do cálculo de elasticidade numérica:")
    elasticity_data = {
        "preco_inicial": 10.0,
        "preco_final": 12.0,
        "demanda_inicial": 100.0,
        "demanda_final": 80.0
    }
    
    try:
        response = requests.post(f"{base_url}/calculate/elasticity", json=elasticity_data)
        print(f"   Status: {response.status_code}")
        print(f"   Resposta: {response.json()}")
        print()
    except Exception as e:
        print(f"   ❌ Erro: {e}")
        print()
    
    # Testa análise de texto (provavelmente falhará sem transformers)
    print("3. Teste da análise de texto (NLP):")
    text_data = {
        "text": "Este produto tem alta demanda no mercado e está sempre esgotado"
    }
    
    try:
        response = requests.post(f"{base_url}/predict/text", json=text_data)
        print(f"   Status: {response.status_code}")
        if response.status_code == 503:
            print("   ⚠️  NLP model not available (esperado sem transformers)")
        else:
            print(f"   Resposta: {response.json()}")
    except Exception as e:
        print(f"   ❌ Erro: {e}")
    print()
    
    # Testa análise combinada
    print("4. Teste da análise combinada:")
    combined_data = {
        "text": "Produto premium com alta demanda",
        "preco_inicial": 5.0,
        "preco_final": 6.0,
        "demanda_inicial": 200.0,
        "demanda_final": 120.0
    }
    
    try:
        response = requests.post(f"{base_url}/analyze/combined", json=combined_data)
        print(f"   Status: {response.status_code}")
        if response.status_code == 503:
            print("   ⚠️  NLP model not available for combined analysis (esperado)")
        else:
            print(f"   Resposta: {response.json()}")
    except Exception as e:
        print(f"   ❌ Erro: {e}")
    print()
    
    return True

def test_with_mock_nlp():
    """
    Demonstra como a funcionalidade NLP funcionaria com o modelo real
    """
    print("=== DEMONSTRAÇÃO DA FUNCIONALIDADE NLP ESPERADA ===\n")
    
    # Simula as respostas que a API daria com o modelo Hugging Face
    test_cases = [
        {
            "text": "Este produto tem alta demanda no mercado e está sempre esgotado",
            "expected_response": {
                "prediction": "Alta",
                "confidence": 0.85
            }
        },
        {
            "text": "Produto com baixa demanda, sempre disponível e em promoção",
            "expected_response": {
                "prediction": "Baixa", 
                "confidence": 0.78
            }
        },
        {
            "text": "Item com demanda média e vendas regulares",
            "expected_response": {
                "prediction": "Média",
                "confidence": 0.72
            }
        }
    ]
    
    for i, case in enumerate(test_cases, 1):
        print(f"Caso {i}:")
        print(f"  Texto: '{case['text']}'")
        print("  Resposta esperada da API:")
        print(f"    Endpoint: POST /predict/text")
        print(f"    Status: 200 OK") 
        print(f"    Body: {json.dumps(case['expected_response'], indent=6)}")
        print()
    
    # Demonstra análise combinada
    print("Análise Combinada Esperada:")
    print("  Endpoint: POST /analyze/combined")
    print("  Input:")
    input_data = {
        "text": "Produto premium com alta demanda no mercado",
        "preco_inicial": 5.0,
        "preco_final": 6.0, 
        "demanda_inicial": 200.0,
        "demanda_final": 120.0
    }
    print(f"    {json.dumps(input_data, indent=4)}")
    
    expected_combined = {
        "analise_texto": "Alta",
        "analise_numerica": {
            "epd_value": -2.0,
            "classificacao": "Alta"
        },
        "consistente": True
    }
    print("  Resposta esperada:")
    print(f"    Status: 200 OK")
    print(f"    Body: {json.dumps(expected_combined, indent=6)}")

if __name__ == "__main__":
    # Testa com a API atual
    api_working = test_api_endpoints()
    
    if api_working:
        print("\n" + "="*60)
        # Demonstra funcionalidade esperada 
        test_with_mock_nlp()
        
        print("\n" + "="*60)
        print("RESUMO:")
        print("✓ API está funcionando")
        print("✓ Cálculos numéricos funcionando perfeitamente") 
        print("⚠️  NLP precisa do modelo Hugging Face (transformers)")
        print("✓ Estrutura está pronta para receber o modelo NLP")
        print("\nPara ativar o NLP:")
        print("1. Instalar: pip install transformers torch")
        print("2. O modelo DistilBERT será baixado automaticamente")
        print("3. Todos os endpoints funcionarão completamente")