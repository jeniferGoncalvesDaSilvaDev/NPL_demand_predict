from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, Any
import uvicorn
from math import isclose
import os

# Try to import transformers with graceful fallback
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("Transformers not available - NLP functionality will be disabled")
    TRANSFORMERS_AVAILABLE = False
    pipeline = None

# Initialize FastAPI app
app = FastAPI(
    title="Demand Elasticity Analysis API",
    description="REST API for demand elasticity analysis combining NLP text classification with numerical elasticity calculations",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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

# Pydantic models for request validation
class TextDemandRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to analyze for demand prediction")

class ElasticityRequest(BaseModel):
    preco_inicial: float = Field(..., gt=0, description="Initial price (must be greater than 0)")
    preco_final: float = Field(..., description="Final price")
    demanda_inicial: float = Field(..., gt=0, description="Initial demand (must be greater than 0)")
    demanda_final: float = Field(..., description="Final demand")

class CombinedAnalysisRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to analyze for demand prediction")
    preco_inicial: float = Field(..., gt=0, description="Initial price (must be greater than 0)")
    preco_final: float = Field(..., description="Final price")
    demanda_inicial: float = Field(..., gt=0, description="Initial demand (must be greater than 0)")
    demanda_final: float = Field(..., description="Final demand")

# Response models
class TextDemandResponse(BaseModel):
    prediction: str
    confidence: float = None

class ElasticityResponse(BaseModel):
    epd_value: float
    classificacao: str

class CombinedAnalysisResponse(BaseModel):
    analise_texto: str
    analise_numerica: ElasticityResponse
    consistente: bool

# Core functions (from original code)
def predict_demand(text: str) -> Dict[str, Any]:
    """
    Predicts demand elasticity classification based on text using NLP
    """
    if classifier is None:
        raise HTTPException(status_code=503, detail="NLP model not available")
    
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
        raise HTTPException(status_code=500, detail=f"Error in NLP prediction: {str(e)}")

def calcular_elasticidade_preco_demanda(preco_inicial: float, preco_final: float,
                                      demanda_inicial: float, demanda_final: float) -> float:
    """
    Calculates price elasticity of demand
    """
    try:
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
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ZeroDivisionError:
        raise HTTPException(status_code=400, detail="Divisão por zero na calculation de elasticidade")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro no cálculo de elasticidade: {str(e)}")

def classificar_elasticidade_por_epd(epd: float) -> str:
    """
    Classifies elasticity based on EPD value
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

# API Endpoints
@app.get("/")
async def root():
    """
    Root endpoint with API information
    """
    return {
        "message": "Demand Elasticity Analysis API",
        "version": "1.0.0",
        "endpoints": {
            "text_prediction": "/predict/text",
            "numerical_calculation": "/calculate/elasticity", 
            "combined_analysis": "/analyze/combined"
        }
    }

@app.post("/predict/text", response_model=TextDemandResponse)
async def predict_demand_from_text(request: TextDemandRequest):
    """
    Predicts demand elasticity classification based on text analysis using NLP
    """
    result = predict_demand(request.text)
    return TextDemandResponse(**result)

@app.post("/calculate/elasticity", response_model=ElasticityResponse)
async def calculate_elasticity(request: ElasticityRequest):
    """
    Calculates price elasticity of demand and provides classification
    """
    result = prever_elasticidade_por_numeros(
        request.preco_inicial,
        request.preco_final,
        request.demanda_inicial,
        request.demanda_final
    )
    return ElasticityResponse(**result)

@app.post("/analyze/combined", response_model=CombinedAnalysisResponse)
async def combined_analysis(request: CombinedAnalysisRequest):
    """
    Performs complete demand analysis combining text and numerical approaches
    """
    result = analisar_demanda_completa(
        request.text,
        request.preco_inicial,
        request.preco_final,
        request.demanda_inicial,
        request.demanda_final
    )
    return CombinedAnalysisResponse(**result)

@app.get("/health")
async def health_check():
    """
    Health check endpoint
    """
    nlp_status = "available" if classifier is not None else "unavailable"
    return {
        "status": "healthy",
        "nlp_model": nlp_status,
        "version": "1.0.0"
    }

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return {"error": "Endpoint not found", "status_code": 404}

@app.exception_handler(422)
async def validation_exception_handler(request, exc):
    return {"error": "Validation error", "details": exc.errors(), "status_code": 422}

@app.exception_handler(500)
async def internal_server_error_handler(request, exc):
    return {"error": "Internal server error", "status_code": 500}

if __name__ == "__main__":
    # Run the application
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=5000,
        reload=True,
        log_level="info"
    )
