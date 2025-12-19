import pandas as pd
import pickle
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix

# --- CONFIGURATION ---
MODEL_PATH = 'src/fraud_model.pkl'
NEW_DATA_PATH = 'data/processed/new_incoming_batch.csv'
SECRET_ANSWERS_PATH = 'data/processed/secret_answers.csv'
OUTPUT_PATH = 'data/processed/fraud_report_2025.csv'

def load_resources():
    print("🔌 Connecting to Model Registry...")
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    return model

def run_batch_job():
    # 1. Load Model
    model = load_resources()
    
    # 2. Ingest New Data
    print(f"📥 Fetching new batch data from {NEW_DATA_PATH}...")
    df_new = pd.read_csv(NEW_DATA_PATH)
    
    # --- FIX: AUTOMATED PREPROCESSING ---
    # The raw data has 'type' (Strings), but the model needs 'type_encoded' (Ints).
    print("⚙️  Applying Feature Engineering...")
    
    if 'type' in df_new.columns:
        # Map: TRANSFER=0, CASH_OUT=1
        type_map = {'TRANSFER': 0, 'CASH_OUT': 1}
        df_new['type_encoded'] = df_new['type'].map(type_map)
        
        # Fill any unknown types (like PAYMENT) with -1 so it doesn't crash
        df_new['type_encoded'] = df_new['type_encoded'].fillna(-1)
    # ------------------------------------
    
    # 3. Validate Columns
    feature_cols = [
        'amount', 'oldbalanceOrg', 'newbalanceOrig', 
        'oldbalanceDest', 'newbalanceDest', 'type_encoded',
        'orig_pagerank', 'dest_pagerank'
    ]
    
    # Check if columns exist
    missing_cols = [col for col in feature_cols if col not in df_new.columns]
    if missing_cols:
        raise ValueError(f"New data is missing required columns: {missing_cols}")

    X_input = df_new[feature_cols]
    
    # 4. Batch Prediction
    print("🚀 Running Fraud Detection Engine...")
    probs = model.predict_proba(X_input)[:, 1] # Probability of Fraud
    preds = (probs > 0.5).astype(int)          # 0 or 1
    
    # 5. Generate Report
    df_new['fraud_probability'] = probs
    df_new['prediction_label'] = preds
    
    # Filter only the flagged transactions
    flagged_tx = df_new[df_new['prediction_label'] == 1]
    
    print(f"⚠️  Flagged {len(flagged_tx)} transactions as suspicious out of {len(df_new)}.")
    
    # 6. Save Report
    flagged_tx.to_csv(OUTPUT_PATH, index=False)
    print(f"📄 Report saved to {OUTPUT_PATH}")

    # --- PERFORMANCE REVIEW ---
    print("\n--- 🔍 PERFORMANCE REVIEW ---")
    try:
        y_true = pd.read_csv(SECRET_ANSWERS_PATH)['isFraud']
        
        # Align lengths just in case
        if len(y_true) != len(preds):
            y_true = y_true.iloc[:len(preds)]
        
        print(classification_report(y_true, preds))
        
        cm = confusion_matrix(y_true, preds)
        print("Confusion Matrix:")
        print(cm)
        
    except FileNotFoundError:
        print("No answer key found (Simulating production mode).")

if __name__ == "__main__":
    run_batch_job()