import os
import json
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

try:
    from data_loader import prepare_dataset
except ImportError:
    from src.data_loader import prepare_dataset

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

def train_and_evaluate():
    # Load dataset
    X_train, X_test, y_train, y_test, train_attacks, test_attacks, X_train_raw, X_test_raw = prepare_dataset()
    
    print("\nTraining RandomForestClassifier...")
    # Instantiate the model with specified hyperparameters
    model = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    
    # Train the model
    model.fit(X_train, y_train)
    print("Model training complete.")
    
    # Evaluate binary classification
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print("\n=== Binary Classification Report (Attack vs Normal) ===")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}\n")
    
    report = classification_report(y_test, y_pred)
    print(report)
    
    print("=== Confusion Matrix ===")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # Multiclass breakdown: check recall for individual attack categories
    print("\n=== Detection Rate by Attack Category ===")
    test_attacks_clean = test_attacks.values
    categories = ["DoS", "Probe", "R2L", "U2R"]
    category_metrics = {}
    
    for cat in categories:
        cat_indices = (test_attacks_clean == cat)
        if sum(cat_indices) > 0:
            # How many of this category were predicted as attack (1)
            cat_y = y_test[cat_indices]
            cat_pred = y_pred[cat_indices]
            detection_rate = (cat_pred == 1).mean()
            category_metrics[cat] = {
                "count": int(sum(cat_indices)),
                "detected": int(sum(cat_pred == 1)),
                "detection_rate": float(detection_rate)
            }
            print(f"{cat}: {sum(cat_pred == 1)}/{sum(cat_indices)} detected ({detection_rate*100:.1f}%)")
        else:
            print(f"{cat}: No samples in test set")
            category_metrics[cat] = {
                "count": 0,
                "detected": 0,
                "detection_rate": 0.0
            }
            
    # Save the model
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, "model.pkl")
    joblib.dump(model, model_path)
    print(f"\nTrained model saved to {model_path}")
    
    # Save evaluation metrics to json for Streamlit UI load
    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "category_metrics": category_metrics
    }
    
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to {metrics_path}")

if __name__ == "__main__":
    train_and_evaluate()
