import os
import pandas as pd
import numpy as np

def load_features_and_target(csv_path, target_col="SalePrice", fillna=0.0):
    df = pd.read_csv(csv_path)
    
    if target_col in df.columns:
        y = df[target_col]
        X = df.drop(columns=[target_col])
    else:
        y = None
        X = df
        
    if fillna is not None:
        X = X.fillna(fillna)
        
    return X, y

def kaggle_setup_and_download(comp: str, data_dir: str = "data"):
    """
    Downloads and unzips competition data.
    """
    import subprocess
    import zipfile
    
    os.makedirs(data_dir, exist_ok=True)

    # Check if running in Colab
    try:
        from google.colab import files
        is_colab = True
    except ImportError:
        is_colab = False

    if is_colab:
        # Prompt user to upload Kaggle API token file.
        files.upload()  # select kaggle.json

        # Put token where kaggle CLI expects it and secure the permissions.
        os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
        subprocess.run(["mv", "kaggle.json", os.path.expanduser("~/.kaggle/")], check=True)
        subprocess.run(["chmod", "600", os.path.expanduser("~/.kaggle/kaggle.json")], check=True)

    # Download and unzip the competition dataset.
    # Using subprocess for kaggle command
    try:
        subprocess.run(["kaggle", "competitions", "download", "-c", comp, "-p", data_dir], check=True)
    except FileNotFoundError:
        print("Kaggle CLI not found. Please ensure 'kaggle' is installed and in your PATH.")
        return data_dir
    except subprocess.CalledProcessError as e:
        print(f"Error downloading data: {e}")
        return data_dir
    
    zip_path = os.path.join(data_dir, f"{comp}.zip")
    if os.path.exists(zip_path):
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(data_dir)
    
    return data_dir

def load_house_prices(data_dir: str):
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))
    return train_df, test_df
