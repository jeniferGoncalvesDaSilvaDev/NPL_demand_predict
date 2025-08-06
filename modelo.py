"""
Módulo de análise de elasticidade de demanda
Contém funções para classificação NLP e cálculos numéricos de elasticidade
"""

from math import isclose
from typing import Dict, Any

# Try to import transformers with graceful fallback
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("Transformers not available - NLP functionality will be disabled")
    TRANSFORMERS_AVAILABLE = False
    pipeline = None

# Initialize NLP pipeline with graceful degradation
classifier = None
if TRANSFORMERS_AVAILABLE:
    try:
        # Try to load the model with CPU only configuration
        classifier = pipeline("text-classification", model="distilbert-base-uncased", device=-1)
        print("NLP model loaded successfully")
    except Exception as e:
        print(f"Warning: Could not load NLP model: {e}")
        print("API will run without NLP functionality")
else:
    print("Transformers library not available - NLP functionality disabled")

# Label mapping for NLP classification
label_mapping = {
    "LABEL_0": "Alta",
    "LABEL_1": "Média", 
    "LABEL_2": "Baixa"
}

def predict_demand(text: str) -> Dict[str, Any]:
    """
    Predicts demand elasticity classification based on text using NLP
    
    Args:
        text (str): Text to analyze for demand prediction
        
    Returns:
        Dict[str, Any]: Dictionary with prediction and confidence
        
    Raises:
        Exception: If NLP model is not available or prediction fails
    """
    if classifier is None:
        raise Exception("NLP model not available")
    
    try:
        result = classifier(text)[0]
        predicted_label = result["label"]
        confidence = result.get("score", 0.0)
        classification = label_mapping.get(predicted_label, "Desconhecida")
        
        return {
            "prediction": classification,
            "confidence": confidence
        }
    except Exception as e:
        raise Exception(f"Error in NLP prediction: {str(e)}")

def calcular_elasticidade_preco_demanda(preco_inicial: float, preco_final: float,
                                      demanda_inicial: float, demanda_final: float) -> float:
    """
    Calculates price elasticity of demand
    
    Args:
        preco_inicial (float): Initial price (must be greater than 0)
        preco_final (float): Final price
        demanda_inicial (float): Initial demand (must be greater than 0)
        demanda_final (float): Final demand
        
    Returns:
        float: Price elasticity of demand value
        
    Raises:
        ValueError: If initial values are zero or price variation is zero
    """
    delta_q = demanda_final - demanda_inicial
    delta_p = preco_final - preco_inicial

    if isclose(preco_inicial, 0.0) or isclose(demanda_inicial, 0.0):
        raise ValueError("Preço ou demanda inicial não pode ser zero.")
    
    if isclose(delta_p, 0.0):
        raise ValueError("Variação de preço não pode ser zero.")

    percentual_q = delta_q / demanda_inicial
    percentual_p = delta_p / preco_inicial

    epd = percentual_q / percentual_p
    return round(epd, 4)

def classificar_elasticidade_por_epd(epd: float) -> str:
    """
    Classifies elasticity based on EPD value
    
    Args:
        epd (float): Price elasticity of demand value
        
    Returns:
        str: Classification (Alta, Média, Baixa)
    """
    if epd < -1:
        return "Alta"
    elif -1 <= epd <= -0.5:
        return "Média"
    else:
        return "Baixa"

def prever_elasticidade_por_numeros(preco_inicial: float, preco_final: float,
                                  demanda_inicial: float, demanda_final: float) -> Dict[str, Any]:
    """
    Predicts elasticity classification based on numerical calculation
    
    Args:
        preco_inicial (float): Initial price
        preco_final (float): Final price
        demanda_inicial (float): Initial demand
        demanda_final (float): Final demand
        
    Returns:
        Dict[str, Any]: Dictionary with EPD value and classification
    """
    epd = calcular_elasticidade_preco_demanda(preco_inicial, preco_final, demanda_inicial, demanda_final)
    classificacao = classificar_elasticidade_por_epd(epd)
    return {
        "epd_value": epd,
        "classificacao": classificacao
    }

def analisar_demanda_completa(texto: str, preco_inicial: float, preco_final: float,
                            demanda_inicial: float, demanda_final: float) -> Dict[str, Any]:
    """
    Complete demand analysis combining text and numerical approaches
    
    Args:
        texto (str): Text to analyze
        preco_inicial (float): Initial price
        preco_final (float): Final price
        demanda_inicial (float): Initial demand
        demanda_final (float): Final demand
        
    Returns:
        Dict[str, Any]: Dictionary with text analysis, numerical analysis, and consistency check
    """
    # Text-based analysis
    resultado_texto_data = predict_demand(texto)
    resultado_texto = resultado_texto_data["prediction"]

    # Numerical analysis
    resultado_numerico = prever_elasticidade_por_numeros(preco_inicial, preco_final, demanda_inicial, demanda_final)

    # Check consistency
    consistencia = resultado_texto == resultado_numerico["classificacao"]

    return {
        "analise_texto": resultado_texto,
        "analise_numerica": resultado_numerico,
        "consistente": consistencia
    }