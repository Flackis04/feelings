"""
Data preprocessing module for sentiment analysis.
Handles text cleaning, tokenization, and feature extraction.
"""

import re
import string
from typing import List, Optional

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# Try to import nltk, handle if not installed
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False


class TextPreprocessor:
    """
    Text preprocessing pipeline for sentiment analysis.
    
    Handles:
    - Lowercasing
    - Punctuation removal
    - Stopword removal
    - Stemming (optional)
    """
    
    def __init__(self, remove_stopwords: bool = True, use_stemming: bool = False):
        """
        Initialize the preprocessor.
        
        Args:
            remove_stopwords: Whether to remove common English stopwords
            use_stemming: Whether to apply Porter stemming
        """
        self.remove_stopwords = remove_stopwords
        self.use_stemming = use_stemming
        
        if NLTK_AVAILABLE and remove_stopwords:
            try:
                self.stop_words = set(stopwords.words('english'))
            except LookupError:
                nltk.download('stopwords', quiet=True)
                self.stop_words = set(stopwords.words('english'))
        else:
            self.stop_words = set()
            
        if NLTK_AVAILABLE and use_stemming:
            self.stemmer = PorterStemmer()
        else:
            self.stemmer = None
    
    def clean_text(self, text: str) -> str:
        """
        Clean a single text string.
        
        Args:
            text: Raw input text
            
        Returns:
            Cleaned text string
        """
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Tokenize
        tokens = text.split()
        
        # Remove stopwords
        if self.remove_stopwords and self.stop_words:
            tokens = [t for t in tokens if t not in self.stop_words]
        
        # Apply stemming
        if self.use_stemming and self.stemmer:
            tokens = [self.stemmer.stem(t) for t in tokens]
        
        return ' '.join(tokens)
    
    def transform(self, texts: List[str]) -> List[str]:
        """
        Clean a list of texts.
        
        Args:
            texts: List of raw text strings
            
        Returns:
            List of cleaned text strings
        """
        return [self.clean_text(text) for text in texts]


class FeatureExtractor:
    """
    Feature extraction using TF-IDF vectorization.
    """
    
    def __init__(
        self, 
        max_features: int = 5000,
        ngram_range: tuple = (1, 2),
        min_df: int = 2
    ):
        """
        Initialize the feature extractor.
        
        Args:
            max_features: Maximum number of features (vocabulary size)
            ngram_range: Range of n-grams to extract
            min_df: Minimum document frequency for a term
        """
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            stop_words='english'
        )
        self._is_fitted = False
    
    def fit(self, texts: List[str]) -> 'FeatureExtractor':
        """
        Fit the vectorizer on training texts.
        
        Args:
            texts: List of preprocessed text strings
            
        Returns:
            Self for method chaining
        """
        self.vectorizer.fit(texts)
        self._is_fitted = True
        return self
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Transform texts to TF-IDF features.
        
        Args:
            texts: List of preprocessed text strings
            
        Returns:
            Sparse matrix of TF-IDF features
        """
        if not self._is_fitted:
            raise ValueError("FeatureExtractor must be fitted before transform")
        return self.vectorizer.transform(texts)
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """
        Fit and transform in one step.
        
        Args:
            texts: List of preprocessed text strings
            
        Returns:
            Sparse matrix of TF-IDF features
        """
        self._is_fitted = True
        return self.vectorizer.fit_transform(texts)
    
    def get_feature_names(self) -> List[str]:
        """Get the feature names (vocabulary)."""
        return self.vectorizer.get_feature_names_out().tolist()


def load_and_prepare_data(
    filepath: str,
    text_column: str,
    label_column: str,
    test_size: float = 0.2,
    random_state: int = 42
) -> tuple:
    """
    Load data from CSV and prepare train/test splits.
    
    Args:
        filepath: Path to CSV file
        text_column: Name of the text column
        label_column: Name of the label column
        test_size: Fraction of data for testing
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    df = pd.read_csv(filepath)
    
    # Remove rows with missing values
    df = df.dropna(subset=[text_column, label_column])
    
    X = df[text_column].tolist()
    y = df[label_column].tolist()
    
    return train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y
    )


# Sample data for testing (when no real data available)
def create_sample_data() -> pd.DataFrame:
    """
    Create sample sentiment data for testing.
    
    Returns:
        DataFrame with sample reviews and labels
    """
    data = {
        'text': [
            "This product is amazing! I love it so much.",
            "Terrible experience. Would not recommend.",
            "Great quality and fast shipping.",
            "Waste of money. Broke after one day.",
            "Exceeded my expectations. Five stars!",
            "Very disappointed with the purchase.",
            "Best purchase I've ever made!",
            "Poor customer service and low quality.",
            "Absolutely wonderful! Highly recommend.",
            "Don't buy this. Complete garbage.",
            "Perfect for my needs. Very satisfied.",
            "Not worth the price at all.",
            "Outstanding product. Will buy again!",
            "Arrived damaged and doesn't work.",
            "Fantastic! Everything I hoped for.",
            "Regret buying this. Total letdown.",
        ],
        'label': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    }
    return pd.DataFrame(data)
