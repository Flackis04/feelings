FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download NLTK data
RUN python -c "import nltk; nltk.download('stopwords', quiet=True)"

# Copy application code
COPY src/ ./src/
COPY models/ ./models/
COPY scripts/ ./scripts/

# Create logs directory
RUN mkdir -p logs

# Environment variables
ENV PYTHONPATH=/app
ENV MODEL_PATH=/app/models/sentiment_model.joblib
ENV VECTORIZER_PATH=/app/models/vectorizer.joblib

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
