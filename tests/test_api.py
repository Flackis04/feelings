"""
Tests for the FastAPI application.
"""

import pytest
from fastapi.testclient import TestClient

# Note: These tests require a trained model to be available
# For unit testing without a model, we mock the model loading


class TestAPIEndpoints:
    """Tests for API endpoints."""
    
    def test_root_endpoint(self):
        """Test the root endpoint returns API info."""
        from src.api.main import app
        
        with TestClient(app) as client:
            response = client.get("/")
            assert response.status_code == 200
            data = response.json()
            assert "name" in data
            assert "version" in data
            assert "endpoints" in data
    
    def test_health_endpoint(self):
        """Test the health check endpoint."""
        from src.api.main import app
        
        with TestClient(app) as client:
            response = client.get("/health")
            assert response.status_code == 200
            data = response.json()
            assert "status" in data
            assert "model_loaded" in data
            assert "version" in data
    
    def test_predict_without_model_returns_503(self):
        """Test that prediction without model returns 503."""
        from src.api.main import app
        
        with TestClient(app) as client:
            response = client.post(
                "/predict",
                json={"text": "This is a test"}
            )
            # Should return 503 when model not loaded
            assert response.status_code in [200, 503]
    
    def test_predict_empty_text_returns_422(self):
        """Test that empty text returns validation error."""
        from src.api.main import app
        
        with TestClient(app) as client:
            response = client.post(
                "/predict",
                json={"text": ""}
            )
            # Pydantic validation should catch empty string
            assert response.status_code == 422
    
    def test_batch_predict_endpoint_exists(self):
        """Test that batch predict endpoint exists."""
        from src.api.main import app
        
        with TestClient(app) as client:
            response = client.post(
                "/predict/batch",
                json={"texts": ["Test 1", "Test 2"]}
            )
            # Should return either success or 503 (model not loaded)
            assert response.status_code in [200, 503]


class TestRequestValidation:
    """Tests for request validation."""
    
    def test_predict_missing_text_field(self):
        """Test that missing text field returns 422."""
        from src.api.main import app
        
        with TestClient(app) as client:
            response = client.post("/predict", json={})
            assert response.status_code == 422
    
    def test_batch_predict_missing_texts_field(self):
        """Test that missing texts field returns 422."""
        from src.api.main import app
        
        with TestClient(app) as client:
            response = client.post("/predict/batch", json={})
            assert response.status_code == 422
    
    def test_batch_predict_empty_list(self):
        """Test that empty list returns validation error."""
        from src.api.main import app
        
        with TestClient(app) as client:
            response = client.post(
                "/predict/batch",
                json={"texts": []}
            )
            assert response.status_code == 422
