"""
Sentiment Classification Model.
Implements training, prediction, and model persistence.
"""

import os
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime

import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from loguru import logger


class SentimentClassifier:
    """
    Sentiment classification model with training and inference capabilities.
    
    Supports multiple model types:
    - logistic_regression: Fast, interpretable baseline
    - random_forest: More powerful ensemble method
    """
    
    SUPPORTED_MODELS = {
        'logistic_regression': LogisticRegression,
        'random_forest': RandomForestClassifier
    }
    
    DEFAULT_PARAMS = {
        'logistic_regression': {
            'max_iter': 1000,
            'random_state': 42,
            'class_weight': 'balanced'
        },
        'random_forest': {
            'n_estimators': 100,
            'max_depth': 10,
            'random_state': 42,
            'class_weight': 'balanced',
            'n_jobs': -1
        }
    }
    
    def __init__(
        self,
        model_type: str = 'logistic_regression',
        model_params: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the classifier.
        
        Args:
            model_type: Type of model to use
            model_params: Optional custom parameters for the model
        """
        if model_type not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model type: {model_type}. "
                f"Choose from: {list(self.SUPPORTED_MODELS.keys())}"
            )
        
        self.model_type = model_type
        
        # Merge default params with custom params
        params = self.DEFAULT_PARAMS[model_type].copy()
        if model_params:
            params.update(model_params)
        
        self.model = self.SUPPORTED_MODELS[model_type](**params)
        self._is_trained = False
        self.training_metrics: Dict[str, float] = {}
        self.training_timestamp: Optional[str] = None
        
        logger.info(f"Initialized {model_type} classifier with params: {params}")
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Optional validation features
            y_val: Optional validation labels
            
        Returns:
            Dictionary of training metrics
        """
        logger.info(f"Training on {X_train.shape[0]} samples...")
        
        # Train the model
        self.model.fit(X_train, y_train)
        self._is_trained = True
        self.training_timestamp = datetime.now().isoformat()
        
        # Calculate training metrics
        train_pred = self.model.predict(X_train)
        self.training_metrics = {
            'train_accuracy': accuracy_score(y_train, train_pred),
            'train_f1': f1_score(y_train, train_pred, average='weighted')
        }
        
        # Calculate validation metrics if provided
        if X_val is not None and y_val is not None:
            val_pred = self.model.predict(X_val)
            self.training_metrics.update({
                'val_accuracy': accuracy_score(y_val, val_pred),
                'val_precision': precision_score(y_val, val_pred, average='weighted'),
                'val_recall': recall_score(y_val, val_pred, average='weighted'),
                'val_f1': f1_score(y_val, val_pred, average='weighted')
            })
        
        logger.info(f"Training complete. Metrics: {self.training_metrics}")
        return self.training_metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of predictions
        """
        if not self._is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get prediction probabilities.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of prediction probabilities
        """
        if not self._is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict_proba(X)
    
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Tuple[Dict[str, float], str]:
        """
        Evaluate the model on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Tuple of (metrics dict, classification report string)
        """
        predictions = self.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, predictions),
            'precision': precision_score(y_test, predictions, average='weighted'),
            'recall': recall_score(y_test, predictions, average='weighted'),
            'f1': f1_score(y_test, predictions, average='weighted')
        }
        
        report = classification_report(y_test, predictions)
        conf_matrix = confusion_matrix(y_test, predictions)
        
        logger.info(f"Test Metrics: {metrics}")
        logger.info(f"\nClassification Report:\n{report}")
        logger.info(f"\nConfusion Matrix:\n{conf_matrix}")
        
        return metrics, report
    
    def save(self, filepath: str) -> None:
        """
        Save the model to disk.
        
        Args:
            filepath: Path to save the model
        """
        if not self._is_trained:
            raise ValueError("Cannot save untrained model")
        
        # Create directory if needed
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'training_metrics': self.training_metrics,
            'training_timestamp': self.training_timestamp
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'SentimentClassifier':
        """
        Load a model from disk.
        
        Args:
            filepath: Path to the saved model
            
        Returns:
            Loaded SentimentClassifier instance
        """
        model_data = joblib.load(filepath)
        
        instance = cls.__new__(cls)
        instance.model = model_data['model']
        instance.model_type = model_data['model_type']
        instance.training_metrics = model_data['training_metrics']
        instance.training_timestamp = model_data['training_timestamp']
        instance._is_trained = True
        
        logger.info(f"Model loaded from {filepath}")
        return instance


def train_and_evaluate_model(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    model_type: str = 'logistic_regression',
    save_path: Optional[str] = None
) -> Tuple[SentimentClassifier, Dict[str, float]]:
    """
    Convenience function to train and evaluate a model.
    
    Args:
        X_train: Training features
        X_test: Test features
        y_train: Training labels
        y_test: Test labels
        model_type: Type of model to use
        save_path: Optional path to save the trained model
        
    Returns:
        Tuple of (trained classifier, test metrics)
    """
    classifier = SentimentClassifier(model_type=model_type)
    classifier.train(X_train, y_train)
    metrics, report = classifier.evaluate(X_test, y_test)
    
    if save_path:
        classifier.save(save_path)
    
    return classifier, metrics
