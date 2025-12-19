import os
import pickle
import pandas as pd
import xgboost as xgb

print("--- DIAGNOSTIC START ---")

# 1. Check Directory
print(f"Current Working Directory: {os.getcwd()}")

# 2. Check Model File
model_path = 'src/fraud_model.pkl'
if os.path.exists(model_path):
    print(f"✅ Found model at: {model_path}")
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Model load failed: {e}")
else:
    print(f"❌ FILE NOT FOUND: {model_path}")
    print("   -> Make sure you are running this from the project root folder!")
    print("   -> Only folders visible should be: src, data, notebooks, etc.")

# 3. Check Data File
data_path = 'data/processed/paysim_with_graph.csv'
if os.path.exists(data_path):
    print(f"✅ Found data at: {data_path}")
else:
    print(f"❌ FILE NOT FOUND: {data_path}")

print("--- DIAGNOSTIC END ---")