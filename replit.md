# Overview

This is a Demand Elasticity Analysis API built with FastAPI that combines Natural Language Processing (NLP) text classification with numerical elasticity calculations. The system analyzes demand patterns through two approaches: processing textual data to predict demand levels (Alta/Média/Baixa) using a pre-trained DistilBERT model, and calculating price elasticity of demand using economic formulas. The API provides REST endpoints for both individual analysis methods and combined analysis workflows.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Modular Structure (Updated August 2025)
The codebase is now organized into three separate files for better maintainability:
- **main.py**: FastAPI application with REST endpoints and HTTP error handling
- **modelo.py**: Core business logic for elasticity calculations and NLP text classification
- **test.py**: Comprehensive unit tests using pytest with 17 test cases covering all functionality

## API Framework
- **FastAPI**: Chosen as the web framework for its automatic API documentation, built-in request validation, and high performance with async support
- **Pydantic Models**: Used for request validation and data serialization, ensuring type safety and automatic API documentation
- **CORS Middleware**: Configured to allow cross-origin requests from any domain for maximum compatibility

## NLP Integration
- **Transformers Library**: Integrates Hugging Face's transformers pipeline for text classification with graceful fallback
- **DistilBERT Model**: Uses "distilbert-base-uncased" as the pre-trained model for demand classification
- **Graceful Degradation**: Implements error handling to continue operation even if the NLP model fails to load or transformers library is unavailable
- **Label Mapping**: Custom mapping system to convert model outputs to business-friendly labels (Alta/Média/Baixa)

## Data Processing
- **Mathematical Calculations**: Implements price elasticity of demand calculations using economic formulas
- **Input Validation**: Comprehensive validation rules including minimum values, positive constraints, and data type checking
- **Error Handling**: Structured error responses using FastAPI's HTTPException for consistent API behavior

## Request/Response Structure
- **Modular Endpoints**: Separate endpoints for text analysis, elasticity calculations, and combined analysis
- **Standardized Models**: Well-defined Pydantic models for each request type with validation rules
- **Field Descriptions**: Comprehensive field documentation for API usability

## Testing Infrastructure
- **Unit Tests**: Complete test coverage with 17 test cases using pytest
- **Mocking**: Uses unittest.mock for testing NLP functionality without requiring actual model loading
- **Integration Tests**: Tests complete workflows and edge cases
- **Error Testing**: Validates proper error handling for invalid inputs

# External Dependencies

## Machine Learning
- **Hugging Face Transformers**: Pre-trained DistilBERT model for text classification
- **PyTorch/TensorFlow**: Underlying ML framework dependencies (implicit through transformers)

## Web Framework
- **FastAPI**: Core web framework with built-in validation and documentation
- **Uvicorn**: ASGI server for running the FastAPI application
- **Pydantic**: Data validation and settings management

## Development Tools
- **Python Standard Library**: Math module for numerical calculations and OS module for environment management
- **CORS Support**: Cross-origin resource sharing for web integration

The system is designed as a stateless API service with no persistent data storage, focusing on real-time analysis and processing of demand elasticity data.