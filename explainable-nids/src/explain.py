import os
import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

try:
    from utils import get_feature_description, FEATURE_DISPLAY_NAMES
except ImportError:
    from src.utils import get_feature_description, FEATURE_DISPLAY_NAMES

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

class SHAPExplainerWrapper:
    def __init__(self):
        # Load trained model and features
        model_path = os.path.join(MODELS_DIR, "model.pkl")
        features_path = os.path.join(MODELS_DIR, "feature_names.pkl")
        
        if not os.path.exists(model_path) or not os.path.exists(features_path):
            raise FileNotFoundError("Model or feature names file not found. Train the model first.")
            
        self.model = joblib.load(model_path)
        self.feature_names = joblib.load(features_path)
        
        # Initialize SHAP explainer
        # RandomForest is a tree model, so TreeExplainer is optimal and fast.
        self.explainer = shap.TreeExplainer(self.model)
        
    def _extract_shap_values(self, shap_out):
        """Handle different output formats of shap_values across SHAP versions"""
        # If it's a list (standard sklearn classification output)
        if isinstance(shap_out, list):
            # We want class 1 (Attack) explanations
            return shap_out[1]
        # If it is a 3D numpy array: (n_samples, n_features, n_classes)
        elif isinstance(shap_out, np.ndarray) and len(shap_out.shape) == 3:
            return shap_out[:, :, 1]
        # If it is an Explanation object (SHAP 0.40+)
        elif hasattr(shap_out, "values"):
            vals = shap_out.values
            if len(vals.shape) == 3:
                return vals[:, :, 1]
            return vals
        return shap_out

    def explain_instance(self, row_encoded, row_raw, top_k=5):
        """
        Explain a single flow prediction.
        
        Parameters:
        - row_encoded: 1D array/Series of scaled, encoded values (features matching training format)
        - row_raw: 1D array/Series of raw, human-readable values (matching KDD feature list)
        
        Returns:
        - dict containing prediction, confidence, top contributing features, and summary.
        """
        # Format input for explainer (needs 2D shape)
        if isinstance(row_encoded, pd.Series):
            df_encoded = pd.DataFrame([row_encoded])
        elif isinstance(row_encoded, np.ndarray):
            df_encoded = pd.DataFrame([row_encoded], columns=self.feature_names)
        else:
            df_encoded = row_encoded
            
        # Get raw prediction probability
        prob = self.model.predict_proba(df_encoded)[0]
        prediction = int(prob[1] >= 0.5)  # 1 = Attack, 0 = Normal
        confidence = float(prob[prediction])
        
        # Compute SHAP values
        raw_shap = self.explainer.shap_values(df_encoded)
        shap_vals_all = self._extract_shap_values(raw_shap)
        shap_vals = shap_vals_all[0]  # get first row
        
        # Build explanation data for all features
        explanations = []
        for i, col in enumerate(self.feature_names):
            val_encoded = df_encoded.iloc[0][col]
            # Try to get raw value, fallback to encoded
            if isinstance(row_raw, pd.Series):
                val_raw = row_raw[col]
            elif isinstance(row_raw, dict):
                val_raw = row_raw.get(col, val_encoded)
            else:
                val_raw = val_encoded
                
            shap_val = shap_vals[i]
            is_positive = shap_val > 0
            
            interpretation = get_feature_description(col, val_raw, is_positive)
            
            explanations.append({
                "feature": col,
                "display_name": FEATURE_DISPLAY_NAMES.get(col, col),
                "shap_value": float(shap_val),
                "raw_value": val_raw,
                "interpretation": interpretation
            })
            
        # Sort features by absolute impact
        explanations_sorted = sorted(explanations, key=lambda x: abs(x["shap_value"]), reverse=True)
        top_features = explanations_sorted[:top_k]
        
        # Generate summary sentence
        # Look for features that support the prediction
        supporting_features = []
        for feat in explanations_sorted:
            # For attack predictions, look for positive SHAP values.
            # For normal predictions, look for negative SHAP values.
            if prediction == 1 and feat["shap_value"] > 0.01:
                supporting_features.append(feat)
            elif prediction == 0 and feat["shap_value"] < -0.01:
                supporting_features.append(feat)
                
        # Take up to top 3 supporting features
        top_supporting = supporting_features[:3]
        
        if prediction == 1:
            if top_supporting:
                reasons = ", ".join([f"{f['display_name'].lower()} ({f['raw_value']})" for f in top_supporting])
                summary = f"Flagged mainly due to high values for: {reasons}."
            else:
                summary = "Flagged as potential attack due to anomalous traffic characteristics."
        else:
            if top_supporting:
                reasons = ", ".join([f"{f['display_name'].lower()} ({f['raw_value']})" for f in top_supporting])
                summary = f"Classified as normal traffic, matching normal baselines for: {reasons}."
            else:
                summary = "Classified as normal traffic, consistent with clean network behaviors."
                
        # Generate raw waterfall figure
        fig, ax = plt.subplots(figsize=(6, 4))
        # Create a horizontal bar chart of the top k features
        top_feats_names = [f["display_name"] for f in top_features][::-1]
        top_feats_vals = [f["shap_value"] for f in top_features][::-1]
        colors = ['#ff0051' if v > 0 else '#008bfb' for v in top_feats_vals]
        
        ax.barh(top_feats_names, top_feats_vals, color=colors)
        ax.axvline(0, color='gray', linestyle='--', linewidth=0.8)
        ax.set_title("Feature Contribution (SHAP Values)")
        ax.set_xlabel("Impact (Blue: normal, Red: attack)")
        plt.tight_layout()
        
        return {
            "prediction": prediction,
            "confidence": confidence,
            "top_features": top_features,
            "summary": summary,
            "fig": fig
        }
        
    def global_feature_importance(self, X_encoded, sample_size=100):
        """
        Compute mean absolute SHAP values across a test set.
        """
        # Downsample if dataset is too large
        if len(X_encoded) > sample_size:
            X_sample = X_encoded.sample(sample_size, random_state=42)
        else:
            X_sample = X_encoded
            
        raw_shap = self.explainer.shap_values(X_sample)
        shap_vals_all = self._extract_shap_values(raw_shap)
        
        mean_abs_shap = np.abs(shap_vals_all).mean(axis=0)
        
        importance_df = pd.DataFrame({
            "feature": self.feature_names,
            "display_name": [FEATURE_DISPLAY_NAMES.get(f, f) for f in self.feature_names],
            "importance": mean_abs_shap
        })
        
        importance_df = importance_df.sort_values(by="importance", ascending=False).reset_index(drop=True)
        return importance_df

if __name__ == "__main__":
    # Test on a single sample to confirm it works
    try:
        from data_loader import prepare_dataset
    except ImportError:
        from src.data_loader import prepare_dataset
        
    X_train, X_test, y_train, y_test, _, _, _, X_test_raw = prepare_dataset()
    
    explainer = SHAPExplainerWrapper()
    print("Testing SHAP explanation on first row of test set...")
    explanation = explainer.explain_instance(X_test.iloc[0], X_test_raw.iloc[0])
    
    print(f"Prediction: {explanation['prediction']} (Confidence: {explanation['confidence']:.2%})")
    print(f"Summary: {explanation['summary']}")
    print("Top features:")
    for f in explanation["top_features"]:
        print(f" - {f['feature']} ({f['display_name']}): SHAP={f['shap_value']:.4f}, Raw={f['raw_value']}")
        
    print("\nComputing global feature importance...")
    global_imp = explainer.global_feature_importance(X_test)
    print("Top 5 global features:")
    print(global_imp.head(5))
