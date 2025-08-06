from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, Any
import uvicorn
import os

# Import model functions
from modelo import (
    predict_demand,
    prever_elasticidade_por_numeros,
    analisar_demanda_completa,
    classifier
)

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
    try:
        result = predict_demand(request.text)
        return TextDemandResponse(**result)
    except Exception as e:
        if "NLP model not available" in str(e):
            raise HTTPException(status_code=503, detail="NLP model not available")
        else:
            raise HTTPException(status_code=500, detail=f"Error in NLP prediction: {str(e)}")

@app.post("/calculate/elasticity", response_model=ElasticityResponse)
async def calculate_elasticity(request: ElasticityRequest):
    """
    Calculates price elasticity of demand and provides classification
    """
    try:
        result = prever_elasticidade_por_numeros(
            request.preco_inicial,
            request.preco_final,
            request.demanda_inicial,
            request.demanda_final
        )
        return ElasticityResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro no cálculo de elasticidade: {str(e)}")

@app.post("/analyze/combined", response_model=CombinedAnalysisResponse)
async def combined_analysis(request: CombinedAnalysisRequest):
    """
    Performs complete demand analysis combining text and numerical approaches
    """
    try:
        result = analisar_demanda_completa(
            request.text,
            request.preco_inicial,
            request.preco_final,
            request.demanda_inicial,
            request.demanda_final
        )
        return CombinedAnalysisResponse(**result)
    except Exception as e:
        if "NLP model not available" in str(e):
            raise HTTPException(status_code=503, detail="NLP model not available for combined analysis")
        elif "Preço ou demanda inicial não pode ser zero" in str(e) or "Variação de preço não pode ser zero" in str(e):
            raise HTTPException(status_code=400, detail=str(e))
        else:
            raise HTTPException(status_code=500, detail=f"Erro na análise combinada: {str(e)}")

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
