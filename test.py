"""
Testes unitários para o módulo de análise de elasticidade de demanda
"""

import pytest
from unittest.mock import patch, MagicMock
from modelo import (
    calcular_elasticidade_preco_demanda,
    classificar_elasticidade_por_epd,
    prever_elasticidade_por_numeros,
    predict_demand,
    analisar_demanda_completa
)


class TestCalcularElasticidadePreco:
    """Testes para a função de cálculo de elasticidade de preço"""
    
    def test_calculo_elasticidade_normal(self):
        """Teste de cálculo normal de elasticidade"""
        resultado = calcular_elasticidade_preco_demanda(
            preco_inicial=10.0,
            preco_final=12.0,
            demanda_inicial=100.0,
            demanda_final=80.0
        )
        # EPD = (% mudança demanda) / (% mudança preço)
        # % mudança demanda = (80-100)/100 = -0.2
        # % mudança preço = (12-10)/10 = 0.2
        # EPD = -0.2/0.2 = -1.0
        assert resultado == -1.0
    
    def test_calculo_elasticidade_alta(self):
        """Teste de cálculo com elasticidade alta"""
        resultado = calcular_elasticidade_preco_demanda(
            preco_inicial=5.0,
            preco_final=6.0,
            demanda_inicial=200.0,
            demanda_final=120.0
        )
        # % mudança demanda = (120-200)/200 = -0.4
        # % mudança preço = (6-5)/5 = 0.2
        # EPD = -0.4/0.2 = -2.0
        assert resultado == -2.0
    
    def test_preco_inicial_zero(self):
        """Teste com preço inicial zero deve gerar erro"""
        with pytest.raises(ValueError, match="Preço ou demanda inicial não pode ser zero"):
            calcular_elasticidade_preco_demanda(0.0, 10.0, 100.0, 80.0)
    
    def test_demanda_inicial_zero(self):
        """Teste com demanda inicial zero deve gerar erro"""
        with pytest.raises(ValueError, match="Preço ou demanda inicial não pode ser zero"):
            calcular_elasticidade_preco_demanda(10.0, 12.0, 0.0, 80.0)
    
    def test_variacao_preco_zero(self):
        """Teste com variação de preço zero deve gerar erro"""
        with pytest.raises(ValueError, match="Variação de preço não pode ser zero"):
            calcular_elasticidade_preco_demanda(10.0, 10.0, 100.0, 80.0)


class TestClassificarElasticidade:
    """Testes para a função de classificação de elasticidade"""
    
    def test_classificacao_alta(self):
        """Teste classificação de elasticidade alta"""
        assert classificar_elasticidade_por_epd(-2.0) == "Alta"
        assert classificar_elasticidade_por_epd(-1.5) == "Alta"
    
    def test_classificacao_media(self):
        """Teste classificação de elasticidade média"""
        assert classificar_elasticidade_por_epd(-1.0) == "Média"
        assert classificar_elasticidade_por_epd(-0.7) == "Média"
        assert classificar_elasticidade_por_epd(-0.5) == "Média"
    
    def test_classificacao_baixa(self):
        """Teste classificação de elasticidade baixa"""
        assert classificar_elasticidade_por_epd(-0.3) == "Baixa"
        assert classificar_elasticidade_por_epd(0.0) == "Baixa"
        assert classificar_elasticidade_por_epd(0.5) == "Baixa"


class TestPreverElasticidadePorNumeros:
    """Testes para a função de previsão por números"""
    
    def test_previsao_completa(self):
        """Teste de previsão completa com classificação"""
        resultado = prever_elasticidade_por_numeros(10.0, 12.0, 100.0, 80.0)
        
        assert resultado["epd_value"] == -1.0
        assert resultado["classificacao"] == "Média"
    
    def test_previsao_alta_elasticidade(self):
        """Teste de previsão com alta elasticidade"""
        resultado = prever_elasticidade_por_numeros(5.0, 6.0, 200.0, 120.0)
        
        assert resultado["epd_value"] == -2.0
        assert resultado["classificacao"] == "Alta"


class TestPredictDemand:
    """Testes para a função de predição por texto (NLP)"""
    
    @patch('modelo.classifier')
    def test_predict_demand_success(self, mock_classifier):
        """Teste bem-sucedido de predição de demanda"""
        # Mock do resultado do classificador
        mock_classifier.return_value = [{"label": "LABEL_0", "score": 0.85}]
        
        resultado = predict_demand("Este produto tem alta demanda")
        
        assert resultado["prediction"] == "Alta"
        assert resultado["confidence"] == 0.85
    
    @patch('modelo.classifier', None)
    def test_predict_demand_no_classifier(self):
        """Teste quando o classificador não está disponível"""
        with pytest.raises(Exception, match="NLP model not available"):
            predict_demand("Texto qualquer")
    
    @patch('modelo.classifier')
    def test_predict_demand_unknown_label(self, mock_classifier):
        """Teste com label desconhecido"""
        mock_classifier.return_value = [{"label": "LABEL_UNKNOWN", "score": 0.7}]
        
        resultado = predict_demand("Texto com label desconhecido")
        
        assert resultado["prediction"] == "Desconhecida"
        assert resultado["confidence"] == 0.7


class TestAnalisarDemandaCompleta:
    """Testes para análise completa de demanda"""
    
    @patch('modelo.classifier')
    def test_analise_completa_consistente(self, mock_classifier):
        """Teste de análise completa com resultados consistentes"""
        # Mock retorna "Alta" (LABEL_0)
        mock_classifier.return_value = [{"label": "LABEL_0", "score": 0.9}]
        
        resultado = analisar_demanda_completa(
            texto="Produto com alta elasticidade",
            preco_inicial=5.0,
            preco_final=6.0,
            demanda_inicial=200.0,
            demanda_final=120.0
        )
        
        assert resultado["analise_texto"] == "Alta"
        assert resultado["analise_numerica"]["epd_value"] == -2.0
        assert resultado["analise_numerica"]["classificacao"] == "Alta"
        assert resultado["consistente"] is True
    
    @patch('modelo.classifier')
    def test_analise_completa_inconsistente(self, mock_classifier):
        """Teste de análise completa com resultados inconsistentes"""
        # Mock retorna "Baixa" (LABEL_2)
        mock_classifier.return_value = [{"label": "LABEL_2", "score": 0.8}]
        
        resultado = analisar_demanda_completa(
            texto="Produto com baixa elasticidade",
            preco_inicial=5.0,
            preco_final=6.0,
            demanda_inicial=200.0,
            demanda_final=120.0  # Isso resulta em elasticidade "Alta"
        )
        
        assert resultado["analise_texto"] == "Baixa"
        assert resultado["analise_numerica"]["classificacao"] == "Alta"
        assert resultado["consistente"] is False


class TestIntegracao:
    """Testes de integração"""
    
    def test_fluxo_completo_calculo_numerico(self):
        """Teste do fluxo completo apenas com cálculo numérico"""
        # Dados de entrada
        preco_inicial = 8.0
        preco_final = 10.0
        demanda_inicial = 150.0
        demanda_final = 120.0
        
        # Cálculo manual esperado
        # % mudança demanda = (120-150)/150 = -0.2
        # % mudança preço = (10-8)/8 = 0.25
        # EPD = -0.2/0.25 = -0.8
        epd_esperado = -0.8
        classificacao_esperada = "Média"  # -1 <= -0.8 <= -0.5
        
        # Teste
        resultado = prever_elasticidade_por_numeros(
            preco_inicial, preco_final, demanda_inicial, demanda_final
        )
        
        assert resultado["epd_value"] == epd_esperado
        assert resultado["classificacao"] == classificacao_esperada
    
    def test_casos_limite_classificacao(self):
        """Teste dos casos limite de classificação"""
        # Teste limite entre Alta e Média (-1.0)
        assert classificar_elasticidade_por_epd(-1.0) == "Média"
        assert classificar_elasticidade_por_epd(-1.0001) == "Alta"
        
        # Teste limite entre Média e Baixa (-0.5)
        assert classificar_elasticidade_por_epd(-0.5) == "Média"
        assert classificar_elasticidade_por_epd(-0.4999) == "Baixa"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])