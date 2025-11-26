"""
Explore the MrBeast YouTube comments dataset structure.
"""

import pandas as pd

# Load the dataset
dataset_path = r"C:\Users\BjRo\.cache\kagglehub\datasets\adilshamim8\mrbeast-youtube-comment-sentiment-analysis\versions\4\sentiment_analysis_dataset.csv"

# Try reading with error handling for malformed rows
df = pd.read_csv(dataset_path, on_bad_lines='skip', engine='python')

print("Dataset shape:", df.shape)
print("\nColumn names:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)
print("\nLabel distribution:")
print(df['Sentiment'].value_counts() if 'Sentiment' in df.columns else "No 'Sentiment' column found")
print("\nMissing values:")
print(df.isnull().sum())
