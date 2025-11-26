"""
Tests for the data preprocessing module.
"""

import pytest
from src.data.preprocessing import TextPreprocessor, FeatureExtractor, create_sample_data


class TestTextPreprocessor:
    """Tests for TextPreprocessor class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.preprocessor = TextPreprocessor(
            remove_stopwords=True, 
            use_stemming=False
        )
    
    def test_clean_text_lowercase(self):
        """Test that text is converted to lowercase."""
        result = self.preprocessor.clean_text("HELLO WORLD")
        assert result == result.lower()
    
    def test_clean_text_removes_urls(self):
        """Test that URLs are removed."""
        text = "Check out https://example.com for more info"
        result = self.preprocessor.clean_text(text)
        assert "https" not in result
        assert "example" not in result
    
    def test_clean_text_removes_punctuation(self):
        """Test that punctuation is removed."""
        text = "Hello, world! How are you?"
        result = self.preprocessor.clean_text(text)
        assert "," not in result
        assert "!" not in result
        assert "?" not in result
    
    def test_clean_text_removes_numbers(self):
        """Test that numbers are removed."""
        text = "I have 5 apples and 10 oranges"
        result = self.preprocessor.clean_text(text)
        assert "5" not in result
        assert "10" not in result
    
    def test_clean_text_handles_empty_string(self):
        """Test handling of empty string."""
        result = self.preprocessor.clean_text("")
        assert result == ""
    
    def test_clean_text_handles_non_string(self):
        """Test handling of non-string input."""
        result = self.preprocessor.clean_text(None)
        assert result == ""
    
    def test_transform_list(self):
        """Test transforming a list of texts."""
        texts = ["Hello World!", "Testing 123"]
        results = self.preprocessor.transform(texts)
        assert len(results) == 2
        assert all(isinstance(r, str) for r in results)


class TestFeatureExtractor:
    """Tests for FeatureExtractor class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.extractor = FeatureExtractor(
            max_features=100,
            ngram_range=(1, 1),
            min_df=1
        )
    
    def test_fit_creates_vocabulary(self):
        """Test that fitting creates a vocabulary."""
        texts = ["hello world", "world hello", "testing one two"]
        self.extractor.fit(texts)
        
        feature_names = self.extractor.get_feature_names()
        assert len(feature_names) > 0
        assert "hello" in feature_names or "world" in feature_names
    
    def test_transform_without_fit_raises(self):
        """Test that transform before fit raises error."""
        with pytest.raises(ValueError):
            self.extractor.transform(["hello world"])
    
    def test_fit_transform(self):
        """Test fit_transform creates features."""
        texts = ["hello world", "world hello"]
        features = self.extractor.fit_transform(texts)
        
        assert features.shape[0] == 2
        assert features.shape[1] > 0
    
    def test_transform_shape(self):
        """Test that transform produces correct shape."""
        train_texts = ["hello world", "testing one two"]
        test_texts = ["hello testing"]
        
        self.extractor.fit(train_texts)
        features = self.extractor.transform(test_texts)
        
        assert features.shape[0] == 1


class TestSampleData:
    """Tests for sample data creation."""
    
    def test_create_sample_data_returns_dataframe(self):
        """Test that sample data is a DataFrame."""
        import pandas as pd
        df = create_sample_data()
        assert isinstance(df, pd.DataFrame)
    
    def test_create_sample_data_has_required_columns(self):
        """Test that sample data has required columns."""
        df = create_sample_data()
        assert 'text' in df.columns
        assert 'label' in df.columns
    
    def test_create_sample_data_has_balanced_labels(self):
        """Test that sample data has balanced labels."""
        df = create_sample_data()
        label_counts = df['label'].value_counts()
        assert label_counts[0] == label_counts[1]
