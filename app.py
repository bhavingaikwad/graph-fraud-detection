# import gradio as gr
# import pandas as pd
# import pickle
# import xgboost as xgb

# # 1. Load the Model (Same logic as before)
# with open('src/fraud_model.pkl', 'rb') as f:
#     model = pickle.load(f)

# # 2. Define the Prediction Function
# def fraud_detector(amount, old_balance_org, new_balance_orig, old_balance_dest, new_balance_dest, type_str):
    
#     # Encode the type (TRANSFER=0, CASH_OUT=1)
#     type_encoded = 0 if type_str == "TRANSFER" else 1
    
#     # Note: In a real app, we would query the database for the PageRank scores.
#     # For this manual demo, we will use the average PageRank of fraud cases 
#     # to show what happens when a "suspicious" node is involved.
#     orig_pagerank = 0.0003 if type_str == "TRANSFER" else 0.0
#     dest_pagerank = 0.0003 if type_str == "TRANSFER" else 0.0
    
#     # Create the DataFrame
#     features = [
#         amount, old_balance_org, new_balance_orig, 
#         old_balance_dest, new_balance_dest, type_encoded,
#         orig_pagerank, dest_pagerank
#     ]
    
#     input_data = pd.DataFrame([features], columns=[
#         'amount', 'oldbalanceOrg', 'newbalanceOrig', 
#         'oldbalanceDest', 'newbalanceDest', 'type_encoded',
#         'orig_pagerank', 'dest_pagerank'
#     ])
    
#     # Predict
#     prob = model.predict_proba(input_data)[0][1]
    
#     # Return Result
#     if prob > 0.5:
#         return f"🚨 FRAUD DETECTED (Confidence: {prob:.1%})"
#     else:
#         return f"✅ Transaction Safe (Risk: {prob:.1%})"

# # 3. Create the Interface
# demo = gr.Interface(
#     fn=fraud_detector,
#     inputs=[
#         gr.Number(label="Transaction Amount ($)", value=10000),
#         gr.Number(label="Sender Old Balance", value=50000),
#         gr.Number(label="Sender New Balance", value=40000),
#         gr.Number(label="Receiver Old Balance", value=0),
#         gr.Number(label="Receiver New Balance", value=10000),
#         gr.Radio(["TRANSFER", "CASH_OUT"], label="Transaction Type", value="TRANSFER")
#     ],
#     outputs="text",
#     title="GuardianAI: Financial Crime Scanner",
#     description="Enter transaction details to detect money laundering patterns using XGBoost + PageRank.",
#     theme="default"
# )

# # 4. Launch
# if __name__ == "__main__":
#     demo.launch()

import streamlit as st
import pandas as pd
import pickle
import xgboost as xgb

# --- 1. CONFIGURATION ---
st.set_page_config(
    page_title="GuardianAI: Fraud Detector",
    page_icon="🛡️",
    layout="wide"
)

# --- 2. LOAD MODEL (Cached for Speed) ---
@st.cache_resource
def load_model():
    # Load the XGBoost model we trained
    with open('src/fraud_model.pkl', 'rb') as f:
        model = pickle.load(f)
    return model

model = load_model()

# --- 3. SIDEBAR (User Inputs) ---
st.sidebar.header("📝 Transaction Details")
st.sidebar.markdown("Enter the transaction metadata below:")

# Input Fields
amount = st.sidebar.number_input("Amount ($)", min_value=0.0, value=10000.0, step=100.0)
type_str = st.sidebar.selectbox("Transaction Type", ["TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT"])

st.sidebar.subheader("Sender Info")
old_balance_org = st.sidebar.number_input("Sender Old Balance", min_value=0.0, value=50000.0)
new_balance_orig = st.sidebar.number_input("Sender New Balance", min_value=0.0, value=40000.0)

st.sidebar.subheader("Receiver Info")
old_balance_dest = st.sidebar.number_input("Receiver Old Balance", min_value=0.0, value=0.0)
new_balance_dest = st.sidebar.number_input("Receiver New Balance", min_value=0.0, value=10000.0)

# --- 4. MAIN DASHBOARD ---
st.title("🛡️ GuardianAI: Financial Crime Scanner")
st.markdown("### Real-Time Money Laundering Detection System")
st.markdown("Powered by **XGBoost** + **Graph PageRank** Analytics")

st.divider()

# Logic Button
if st.button("🔍 Analyze Transaction", type="primary"):
    
    # A. Preprocessing
    # 1. Encode Type (Matches training logic)
    type_encoded = 0 if type_str == "TRANSFER" else 1
    
    # 2. Simulate Graph Features (PageRank)
    # In a real system, we would query the Graph Database here.
    # For this demo, we simulate high PageRank for TRANSFERs to show the effect.
    orig_pagerank = 0.0003 if type_str == "TRANSFER" else 0.0
    dest_pagerank = 0.0003 if type_str == "TRANSFER" else 0.0

    # 3. Create DataFrame
    features = [
        'amount', 'oldbalanceOrg', 'newbalanceOrig', 
        'oldbalanceDest', 'newbalanceDest', 'type_encoded',
        'orig_pagerank', 'dest_pagerank'
    ]
    
    input_values = [
        amount, old_balance_org, new_balance_orig, 
        old_balance_dest, new_balance_dest, type_encoded,
        orig_pagerank, dest_pagerank
    ]
    
    input_df = pd.DataFrame([input_values], columns=features)
    
    # B. Prediction
    # Get probability of Class 1 (Fraud)
    fraud_prob = model.predict_proba(input_df)[0][1]
    is_fraud = fraud_prob > 0.5
    
    # C. Display Results (3 Columns)
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        st.subheader("Assessment")
        if is_fraud:
            st.error("🚨 FRAUD DETECTED")
        else:
            st.success("✅ TRANSACTION SAFE")
            
    with col2:
        st.subheader("Confidence")
        st.metric("Risk Probability", f"{fraud_prob:.2%}")
        # Progress bar color logic
        bar_color = "red" if is_fraud else "green"
        st.progress(float(fraud_prob))
        
    with col3:
        st.subheader("Network Context")
        st.metric("Sender PageRank", f"{orig_pagerank:.5f}")
        st.metric("Receiver PageRank", f"{dest_pagerank:.5f}", 
                  delta="High Centrality" if dest_pagerank > 0 else "Normal")

    # D. Explanation Section
    st.info("ℹ️ **Why this result?** The model combined the transaction amount with the **PageRank centrality** of the accounts. High PageRank indicates the receiver is a 'hub' in the network, often associated with money mule rings.")