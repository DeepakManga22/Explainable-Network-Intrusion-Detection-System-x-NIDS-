import sys
import os
# Append src to path so pickled custom classes (like RobustLabelEncoder) can be imported
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import json
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import joblib

# Relative import setup
from src.utils import map_attack_type, COLUMNS, CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.explain import SHAPExplainerWrapper

# Page configuration
st.set_page_config(
    page_title="Explainable Network Intrusion Detection System (x-NIDS)",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling
st.markdown("""
<style>
    /* Dark Mode Glassmorphism Theme overrides */
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    .metric-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    }
    .verdict-attack {
        background: linear-gradient(135deg, #7c1a22 0%, #bd2c38 100%);
        border: 1px solid #f85149;
        border-radius: 12px;
        padding: 20px;
        color: white;
        text-shadow: 0 2px 4px rgba(0, 0, 0, 0.5);
        box-shadow: 0 8px 24px rgba(248, 81, 73, 0.2);
    }
    .verdict-normal {
        background: linear-gradient(135deg, #124d26 0%, #238636 100%);
        border: 1px solid #3fb950;
        border-radius: 12px;
        padding: 20px;
        color: white;
        text-shadow: 0 2px 4px rgba(0, 0, 0, 0.5);
        box-shadow: 0 8px 24px rgba(63, 185, 80, 0.2);
    }
    .explanation-box {
        background-color: #1f242c;
        border-left: 5px solid #2f80ed;
        border-radius: 4px;
        padding: 15px;
        margin: 15px 0;
        color: #e2e8f0;
    }
    .sidebar-header {
        font-weight: 700;
        color: #58a6ff;
        font-size: 1.1rem;
        margin-top: 15px;
        margin-bottom: 5px;
    }
    .footer {
        text-align: center;
        font-size: 0.8rem;
        color: #8b949e;
        padding: 20px 0;
        border-top: 1px solid #21262d;
        margin-top: 40px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load model preprocessors
@st.cache_resource
def load_nids_assets():
    models_dir = os.path.join(os.path.dirname(__file__), "models")
    encoders = joblib.load(os.path.join(models_dir, "encoders.pkl"))
    scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
    feature_names = joblib.load(os.path.join(models_dir, "feature_names.pkl"))
    
    # Initialize explainer
    explainer = SHAPExplainerWrapper()
    
    # Load training metrics
    metrics = {}
    metrics_path = os.path.join(models_dir, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
            
    return encoders, scaler, feature_names, explainer, metrics

# Load references / assets
try:
    encoders, scaler, feature_names, explainer_wrapper, metrics = load_nids_assets()
    assets_loaded = True
except Exception as e:
    assets_loaded = False
    st.error(f"Error loading models or encoders: {e}. Please ensure you run training first via `python src/train_model.py`.")

# Main app title
st.title("🛡️ Explainable Network Intrusion Detection System (x-NIDS)")
st.caption("A Machine Learning powered IDS providing transparent, interpretable network flow diagnostics via SHAP.")

if assets_loaded:
    # Sidebar
    st.sidebar.markdown("<div class='sidebar-header'>🔌 Data Ingestion</div>", unsafe_allow_html=True)
    
    # Selection of loading sample data or uploading custom data
    data_source = st.sidebar.radio(
        "Choose Network Flow Source:",
        ["Load Demo Sample flows", "Upload Custom CSV Flow(s)"]
    )
    
    uploaded_df = None
    
    if data_source == "Load Demo Sample flows":
        sample_path = os.path.join(os.path.dirname(__file__), "sample_data", "sample_flows.csv")
        if os.path.exists(sample_path):
            uploaded_df = pd.read_csv(sample_path)
            st.sidebar.success("Loaded demo flows.")
        else:
            st.sidebar.error("Sample flows file not found. Check project structure.")
    else:
        uploaded_file = st.sidebar.file_uploader("Upload CSV Network Flows", type=["csv"])
        if uploaded_file is not None:
            try:
                uploaded_df = pd.read_csv(uploaded_file)
                st.sidebar.success("Successfully uploaded CSV.")
            except Exception as e:
                st.sidebar.error(f"Error reading CSV: {e}")
                
    # Sidebar - Model Metrics Display
    st.sidebar.markdown("<div class='sidebar-header'>📊 Model Performance</div>", unsafe_allow_html=True)
    if metrics:
        col1, col2 = st.sidebar.columns(2)
        col1.metric("Model Accuracy", f"{metrics['accuracy']:.2%}")
        col2.metric("Detection Rate (Recall)", f"{metrics['recall']:.2%}")
        
        st.sidebar.markdown("**F1-Score:** {:.2%}".format(metrics['f1']))
        st.sidebar.markdown("**Precision:** {:.2%}".format(metrics['precision']))
        
        # Display detection rate by attack category if present
        st.sidebar.markdown("**Category Isolation Rate:**")
        for cat, details in metrics.get("category_metrics", {}).items():
            if details["count"] > 0:
                st.sidebar.caption(f"- {cat}: {details['detection_rate']:.1%}")
    else:
        st.sidebar.info("No training metrics JSON found. Run model training to view model statistics.")
        
    # Main content tabs
    tab_analyzer, tab_global = st.tabs(["🔍 Flow Analyzer", "🌐 Global Explanations & Insights"])
    
    # ------------------
    # TAB 1: FLOW ANALYZER
    # ------------------
    with tab_analyzer:
        if uploaded_df is not None:
            # Check columns
            missing_cols = [c for c in feature_names if c not in uploaded_df.columns]
            if len(missing_cols) > 0:
                st.warning(f"Uploaded CSV is missing these expected features: {missing_cols[:5]}... Attempting to map or fill.")
                
            st.subheader("Loaded Network Flows")
            st.write("Select a flow below to run diagnostic inspections:")
            
            # Show a brief table of rows
            df_display = uploaded_df.copy()
            if "class" in df_display.columns:
                # Format to show true class label
                df_display["True Category"] = df_display["class"].apply(map_attack_type)
                
            st.dataframe(df_display.head(10), use_container_width=True)
            
            # Row selection
            selected_idx = st.selectbox(
                "Select Flow Row ID to Analyze:",
                options=list(range(len(uploaded_df))),
                format_func=lambda idx: f"Flow #{idx} | Proto: {uploaded_df.iloc[idx].get('protocol_type', 'unknown')} | Service: {uploaded_df.iloc[idx].get('service', 'unknown')} | True Class: {uploaded_df.iloc[idx].get('class', 'unknown')}"
            )
            
            # Get selected row
            raw_row = uploaded_df.iloc[selected_idx]
            
            # Preprocess the row for prediction
            # Convert raw_row to a single DataFrame row matching features
            row_dict = {}
            for col in feature_names:
                if col in raw_row:
                    row_dict[col] = raw_row[col]
                else:
                    # Fill missing
                    row_dict[col] = 0.0 if col in NUMERIC_FEATURES else "normal"
            
            df_row = pd.DataFrame([row_dict])
            
            # Encode categorical features
            encoded_row = df_row.copy()
            for col in CATEGORICAL_FEATURES:
                encoded_row[col] = encoders[col].transform(df_row[col])
                
            # Scale numeric features
            encoded_row[NUMERIC_FEATURES] = scaler.transform(encoded_row[NUMERIC_FEATURES])
            
            # Predict and Explain
            with st.spinner("Analyzing network flow with SHAP..."):
                explanation = explainer_wrapper.explain_instance(encoded_row.iloc[0], raw_row, top_k=5)
                
            # Layout predictions and verdict
            st.markdown("---")
            ver_col, info_col = st.columns([1.5, 2])
            
            with ver_col:
                is_attack = explanation["prediction"] == 1
                verdict_class = "verdict-attack" if is_attack else "verdict-normal"
                verdict_text = "🚨 ATTACK DETECTED" if is_attack else "✅ NORMAL TRAFFIC"
                
                # Styled Verdict Box
                st.markdown(f"""
                <div class="{verdict_class}">
                    <h2 style='margin:0; text-align:center; color:white;'>{verdict_text}</h2>
                    <h4 style='margin:10px 0 0 0; text-align:center; color:white; font-weight:400;'>
                        Confidence: {explanation['confidence']:.2%}
                    </h4>
                </div>
                """, unsafe_allow_html=True)
                
                st.write("")
                # True class info
                if "class" in raw_row:
                    true_cls = raw_row["class"]
                    true_cat = map_attack_type(true_cls)
                    st.info(f"**Metadata Labels:**\n- Raw Class: `{true_cls}`\n- Attack Category: `{true_cat}`")
                    
            with info_col:
                st.markdown("### Natural Language Interpretation")
                st.markdown(f"""
                <div class="explanation-box">
                    <strong>NIDS Summary Statement:</strong><br>
                    {explanation['summary']}
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("**Top Local Contributors (SHAP Impact):**")
                for i, feat in enumerate(explanation["top_features"]):
                    arrow = "🔺" if feat["shap_value"] > 0 else "🔹"
                    st.markdown(f"{i+1}. {arrow} **{feat['display_name']}** (val: `{feat['raw_value']}`): *{feat['interpretation']}*")
                    
            # Visualizations
            st.markdown("---")
            chart_col, exp_col = st.columns([2, 1.5])
            
            with chart_col:
                st.markdown("### Feature Importance Breakdown")
                st.pyplot(explanation["fig"])
                
            with exp_col:
                st.markdown("### How to interpret this chart:")
                st.markdown("""
                - **SHAP values** quantify how much each network feature pushed the model's prediction away from the baseline average.
                - <span style="color:#ff0051; font-weight:bold;">Red bars (positive SHAP)</span> represent features that pushed the model towards classifying this packet as an **Attack**.
                - <span style="color:#008bfb; font-weight:bold;">Blue bars (negative SHAP)</span> represent features that supported a **Normal** classification.
                - The length of the bar correlates with the strength of the feature's influence.
                """, unsafe_allow_html=True)
                
                with st.expander("🔬 See Explainer Waterfall Details"):
                    st.markdown("""
                    For this single decision, the model starts at an average baseline output (base value). 
                    The SHAP values are added/subtracted step-by-step:
                    """)
                    waterfall_df = pd.DataFrame(explanation["top_features"])[["display_name", "raw_value", "shap_value"]]
                    waterfall_df.columns = ["Feature", "Value", "SHAP Impact"]
                    waterfall_df["Value"] = waterfall_df["Value"].astype(str)
                    st.dataframe(waterfall_df, use_container_width=True)
        else:
            st.info("Please load or upload network flow data in the sidebar to start analysis.")
            
    # ------------------
    # TAB 2: GLOBAL INSIGHTS
    # ------------------
    with tab_global:
        st.subheader("Global Explanations & Model Transparency")
        st.markdown("""
        This section displays the global logic of our NIDS. Instead of looking at individual connections, 
        we aggregate SHAP values across a test set of network traffic to discover the features the model relies on *overall*.
        """)
        
        # Load reference test set to show global explanations
        @st.cache_data
        def load_test_ref():
            test_path = os.path.join(os.path.dirname(__file__), "data", "KDDTest+.txt")
            if os.path.exists(test_path):
                df = pd.read_csv(test_path, names=COLUMNS, header=None)
                # Parse
                y = (df["class"].apply(lambda x: str(x).strip().lower().rstrip('.')) != "normal").astype(int)
                X = df.drop(columns=["class", "difficulty_level"])
                # Encode
                X_enc = X.copy()
                for col in CATEGORICAL_FEATURES:
                    X_enc[col] = encoders[col].transform(X[col])
                # Scale
                X_enc[NUMERIC_FEATURES] = scaler.transform(X_enc[NUMERIC_FEATURES])
                return X_enc, y
            return None, None
            
        X_test_ref, y_test_ref = load_test_ref()
        
        if X_test_ref is not None:
            with st.spinner("Computing global feature importance across reference data..."):
                global_imp = explainer_wrapper.global_feature_importance(X_test_ref, sample_size=150)
                
            col_chart, col_desc = st.columns([2, 1.5])
            
            with col_chart:
                fig, ax = plt.subplots(figsize=(6, 4.5))
                top_global = global_imp.head(10).iloc[::-1]
                ax.barh(top_global["display_name"], top_global["importance"], color="#58a6ff")
                ax.set_title("Global Feature Importance (Mean Absolute SHAP Value)")
                ax.set_xlabel("Average Impact Magnitude |SHAP|")
                plt.tight_layout()
                st.pyplot(fig)
                
            with col_desc:
                st.markdown("### Top Global Decision Drivers")
                st.markdown("""
                These are the top 5 features driving NIDS classifications globally:
                """)
                for i, row_vals in global_imp.head(5).iterrows():
                    st.markdown(f"**{i+1}. {row_vals['display_name']}** (`{row_vals['feature']}`)")
                    st.caption(f"Global impact magnitude: {row_vals['importance']:.4f}")
                    
                st.markdown("""
                > **Security Insight**: If features like **Login Status** or **SYN Error Rates** rank high, it shows the model is heavily focusing on network state handshakes (DoS) and authentication logs (Brute force/Probe) to distinguish attacks, which matches cybersecurity intuition.
                """)
        else:
            st.warning("Reference test dataset not found in `data/` to compute global SHAP values.")

else:
    st.warning("Please ensure that you have trained the model first. Go to terminal and run `python src/train_model.py` to generate the classifier and preprocessing pipelines.")

# Footer
st.markdown("""
<div class="footer">
    Developed as an Explainable NIDS Solution using Streamlit, Scikit-learn, and SHAP. 
    Disclaimer: The underlying NSL-KDD dataset is designed for academic demonstration and may not capture modern high-speed protocol complexities.
</div>
""", unsafe_allow_html=True)
