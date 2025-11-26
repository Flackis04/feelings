"""
Tests for the sentiment classifier model.
"""

import pytest
import numpy as np
import tempfile
import os

from src.models.classifier import SentimentClassifier, train_and_evaluate_model
from src.data.preprocessing import TextPreprocessor, FeatureExtractor, create_sample_data


class TestSentimentClassifier:
    """Tests for SentimentClassifier class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        # Simple synthetic data
        X = np.random.rand(100, 50)
        y = np.random.randint(0, 2, 100)
        return X, y
    
    @pytest.fixture
    def trained_classifier(self, sample_data):
        """Create a trained classifier."""
        X, y = sample_data
        classifier = SentimentClassifier(model_type='logistic_regression')
        classifier.train(X, y)
        return classifier
    
    def test_init_logistic_regression(self):
        """Test initializing logistic regression classifier."""
        classifier = SentimentClassifier(model_type='logistic_regression')
        assert classifier.model_type == 'logistic_regression'
        assert classifier._is_trained is False
    
    def test_init_random_forest(self):
        """Test initializing random forest classifier."""
        classifier = SentimentClassifier(model_type='random_forest')
        assert classifier.model_type == 'random_forest'
    
    def test_init_invalid_model_type(self):
        """Test that invalid model type raises error."""
        with pytest.raises(ValueError):
            SentimentClassifier(model_type='invalid_model')
    
    def test_train_sets_is_trained(self, sample_data):
        """Test that training sets the trained flag."""
        X, y = sample_data
        classifier = SentimentClassifier()
        classifier.train(X, y)
        assert classifier._is_trained is True
    
    def test_train_returns_metrics(self, sample_data):
        """Test that training returns metrics."""
        X, y = sample_data
        classifier = SentimentClassifier()
        metrics = classifier.train(X, y)
        
        assert 'train_accuracy' in metrics
        assert 'train_f1' in metrics
    
    def test_train_with_validation(self, sample_data):
        """Test training with validation data."""
        X, y = sample_data
        classifier = SentimentClassifier()
        
        # Split into train/val
        X_train, X_val = X[:80], X[80:]
        y_train, y_val = y[:80], y[80:]
        
        metrics = classifier.train(X_train, y_train, X_val, y_val)
        
        assert 'val_accuracy' in metrics
        assert 'val_f1' in metrics
    
    def test_predict_before_training_raises(self):
        """Test that predicting before training raises error."""
        classifier = SentimentClassifier()
        with pytest.raises(ValueError):
            classifier.predict(np.random.rand(10, 50))
    
    def test_predict_shape(self, trained_classifier, sample_data):
        """Test that predictions have correct shape."""
        X, _ = sample_data
        predictions = trained_classifier.predict(X)
        assert predictions.shape[0] == X.shape[0]
    
    def test_predict_proba_shape(self, trained_classifier, sample_data):
        """Test that probability predictions have correct shape."""
        X, _ = sample_data
        probas = trained_classifier.predict_proba(X)
        assert probas.shape[0] == X.shape[0]
        assert probas.shape[1] == 2  # Binary classification
    
    def test_evaluate_returns_metrics(self, trained_classifier, sample_data):
        """Test that evaluation returns metrics."""
        X, y = sample_data
        metrics, report = trained_classifier.evaluate(X, y)
        
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert isinstance(report, str)
    
    def test_save_and_load(self, trained_classifier, sample_data):
        """Test saving and loading a model."""
        X, _ = sample_data
        
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "model.joblib")
            
            # Save
            trained_classifier.save(filepath)
            assert os.path.exists(filepath)
            
            # Load
            loaded_classifier = SentimentClassifier.load(filepath)
            assert loaded_classifier._is_trained is True
            assert loaded_classifier.model_type == trained_classifier.model_type
            
            # Predictions should match
            orig_preds = trained_classifier.predict(X)
            loaded_preds = loaded_classifier.predict(X)
            np.testing.assert_array_equal(orig_preds, loaded_preds)
    
    def test_save_untrained_raises(self):
        """Test that saving untrained model raises error."""
        classifier = SentimentClassifier()
        with pytest.raises(ValueError):
            classifier.save("model.joblib")


class TestTrainAndEvaluate:
    """Tests for the convenience training function."""
    
    def test_train_and_evaluate(self):
        """Test the train_and_evaluate_model function."""
        X = np.random.rand(100, 50)
        y = np.random.randint(0, 2, 100)
        
        X_train, X_test = X[:80], X[80:]
        y_train, y_test = y[:80], y[80:]
        
        classifier, metrics = train_and_evaluate_model(
            X_train, X_test, y_train, y_test,
            model_type='logistic_regression'
        )
        
        assert classifier._is_trained
        assert 'accuracy' in metrics


class TestEndToEndPipeline:
    """End-to-end integration tests."""
    
    def test_full_pipeline(self):
        """Test complete pipeline from data to predictions."""
        # Create sample data
        df = create_sample_data()
        texts = df['text'].tolist()
        labels = df['label'].tolist()
        
        # Preprocess
        preprocessor = TextPreprocessor()
        cleaned_texts = preprocessor.transform(texts)
        
        # Extract features
        extractor = FeatureExtractor(max_features=100, min_df=1)
        features = extractor.fit_transform(cleaned_texts)
        
        # Train model
        classifier = SentimentClassifier(model_type='logistic_regression')
        classifier.train(features, np.array(labels))
        
        # Make predictions
        predictions = classifier.predict(features)
        
        assert len(predictions) == len(texts)
        assert all(p in [0, 1] for p in predictions)
