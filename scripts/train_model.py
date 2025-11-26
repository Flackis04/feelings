"""
Training script for the sentiment classifier.
Run this script to train and save a model.
"""

import os
import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from loguru import logger

from src.data.preprocessing import (
    TextPreprocessor, 
    FeatureExtractor, 
    create_sample_data
)
from src.models.classifier import SentimentClassifier


def setup_logging():
    """Configure logging."""
    log_dir = project_root / "logs"
    log_dir.mkdir(exist_ok=True)
    
    logger.add(
        log_dir / "training.log",
        rotation="10 MB",
        level="INFO"
    )


def train_model(
    data_path: str = None,
    model_type: str = "logistic_regression",
    output_dir: str = "models"
):
    """
    Train and save a sentiment classification model.
    
    Args:
        data_path: Path to training data CSV (optional, uses sample data if None)
        model_type: Type of model to train
        output_dir: Directory to save trained model
    """
    setup_logging()
    logger.info("Starting model training...")
    
    # Create output directory
    output_path = project_root / output_dir
    output_path.mkdir(exist_ok=True)
    
    # Load data
    if data_path:
        import pandas as pd
        logger.info(f"Loading data from {data_path}")
        df = pd.read_csv(data_path)
        texts = df['text'].tolist()
        labels = df['label'].tolist()
    else:
        logger.info("Using sample data for training (demo mode)")
        df = create_sample_data()
        texts = df['text'].tolist()
        labels = df['label'].tolist()
    
    logger.info(f"Loaded {len(texts)} samples")
    
    # Preprocess texts
    logger.info("Preprocessing texts...")
    preprocessor = TextPreprocessor(remove_stopwords=True, use_stemming=False)
    cleaned_texts = preprocessor.transform(texts)
    
    # Extract features
    logger.info("Extracting features...")
    feature_extractor = FeatureExtractor(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=1  # Use min_df=1 for small datasets
    )
    features = feature_extractor.fit_transform(cleaned_texts)
    
    logger.info(f"Feature matrix shape: {features.shape}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        features, 
        np.array(labels),
        test_size=0.2,
        random_state=42,
        stratify=labels
    )
    
    logger.info(f"Training set: {X_train.shape[0]} samples")
    logger.info(f"Test set: {X_test.shape[0]} samples")
    
    # Train model
    logger.info(f"Training {model_type} model...")
    classifier = SentimentClassifier(model_type=model_type)
    training_metrics = classifier.train(X_train, y_train)
    
    # Evaluate
    logger.info("Evaluating model...")
    test_metrics, report = classifier.evaluate(X_test, y_test)
    
    print("\n" + "="*50)
    print("TRAINING RESULTS")
    print("="*50)
    print(f"\nModel type: {model_type}")
    print(f"\nTraining Metrics:")
    for key, value in training_metrics.items():
        print(f"  {key}: {value:.4f}")
    
    print(f"\nTest Metrics:")
    for key, value in test_metrics.items():
        print(f"  {key}: {value:.4f}")
    
    print(f"\nClassification Report:\n{report}")
    print("="*50)
    
    # Save model and vectorizer
    model_path = output_path / "sentiment_model.joblib"
    vectorizer_path = output_path / "vectorizer.joblib"
    
    classifier.save(str(model_path))
    joblib.dump(feature_extractor, vectorizer_path)
    
    logger.info(f"Model saved to {model_path}")
    logger.info(f"Vectorizer saved to {vectorizer_path}")
    
    print(f"\n✅ Model saved to: {model_path}")
    print(f"✅ Vectorizer saved to: {vectorizer_path}")
    
    return classifier, feature_extractor


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Train sentiment classifier")
    parser.add_argument(
        "--data", 
        type=str, 
        default=None,
        help="Path to training data CSV"
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="logistic_regression",
        choices=["logistic_regression", "random_forest"],
        help="Type of model to train"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models",
        help="Directory to save trained model"
    )
    
    args = parser.parse_args()
    
    train_model(
        data_path=args.data,
        model_type=args.model_type,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()
