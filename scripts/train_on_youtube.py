"""
Train sentiment model on MrBeast YouTube comments dataset.
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from loguru import logger

from src.data.preprocessing import TextPreprocessor, FeatureExtractor
from src.models.classifier import SentimentClassifier


def setup_logging():
    """Configure logging."""
    log_dir = project_root / "logs"
    log_dir.mkdir(exist_ok=True)
    
    logger.add(
        log_dir / "training_youtube.log",
        rotation="10 MB",
        level="INFO"
    )


def load_youtube_dataset():
    """Load and prepare the MrBeast YouTube comments dataset."""
    dataset_path = r"C:\Users\BjRo\.cache\kagglehub\datasets\adilshamim8\mrbeast-youtube-comment-sentiment-analysis\versions\4\sentiment_analysis_dataset.csv"
    
    logger.info(f"Loading dataset from {dataset_path}")
    df = pd.read_csv(dataset_path, on_bad_lines='skip', engine='python')
    
    # Remove rows with missing comments
    df = df.dropna(subset=['Comment'])
    
    logger.info(f"Loaded {len(df)} comments")
    logger.info(f"Label distribution:\n{df['Sentiment'].value_counts()}")
    
    # Convert sentiment labels to numeric
    # Positive = 1, Neutral = 0, Negative = -1 (or 2 for multi-class)
    label_map = {
        'Positive': 1,
        'Neutral': 0,
        'Negative': 2
    }
    
    texts = df['Comment'].tolist()
    labels = df['Sentiment'].map(label_map).tolist()
    
    return texts, labels


def train_model_on_youtube_data(
    model_type: str = "logistic_regression",
    output_dir: str = "models"
):
    """
    Train sentiment model on YouTube comments.
    
    Args:
        model_type: Type of model to train
        output_dir: Directory to save trained model
    """
    setup_logging()
    logger.info("Starting YouTube comments model training...")
    
    # Create output directory
    output_path = project_root / output_dir
    output_path.mkdir(exist_ok=True)
    
    # Load data
    texts, labels = load_youtube_dataset()
    
    # Preprocess texts
    logger.info("Preprocessing texts...")
    preprocessor = TextPreprocessor(remove_stopwords=True, use_stemming=False)
    cleaned_texts = preprocessor.transform(texts)
    
    # Extract features
    logger.info("Extracting features...")
    feature_extractor = FeatureExtractor(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2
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
    print("TRAINING RESULTS - YOUTUBE COMMENTS")
    print("="*50)
    print(f"\nModel type: {model_type}")
    print(f"Dataset: MrBeast YouTube Comments ({len(texts)} samples)")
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
    print(f"\n🎯 Model is now trained on {len(texts)} YouTube comments!")
    
    return classifier, feature_extractor


if __name__ == "__main__":
    train_model_on_youtube_data()
