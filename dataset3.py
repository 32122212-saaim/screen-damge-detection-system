# pip install kagglehub

import os
import kagglehub

# Set Kaggle credentials directory
kaggle_config_dir = os.path.expanduser("~/.kaggle")
os.environ['KAGGLE_CONFIG_DIR'] = kaggle_config_dir

# Set download location to current project directory
download_dir = r"C:\Users\ic\Desktop\machine learning project"
os.environ['KAGGLEHUB_HOME'] = download_dir

# Download latest version
try:
    path = kagglehub.dataset_download("abdulmalik1518/mobiles-dataset-2025")
    print("Dataset downloaded successfully!")
    print(f"Dataset location: {path}")
except Exception as e:
    print(f"Error downloading dataset: {e}")
    print("Make sure kaggle.json is in C:\\Users\\ic\\.kaggle\\")
