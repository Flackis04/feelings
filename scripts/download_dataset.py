"""
Download MrBeast YouTube comments dataset from Kaggle.
"""

import kagglehub

# Download latest version
path = kagglehub.dataset_download("adilshamim8/mrbeast-youtube-comment-sentiment-analysis")

print("Path to dataset files:", path)
