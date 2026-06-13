import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def evaluate_models(models, X_test, y_test):
    """
    Evaluate trained models and return performance summary as a DataFrame.
    """
    results = []

    for name, model in models.items():
        y_pred = model.predict(X_test)

        # Some models may not support predict_proba
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_prob)
        else:
            auc = None

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-Score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": auc
        })

    # Convert results into DataFrame
    results_df = pd.DataFrame(results)
    print("\n===== Model Performance Summary =====\n")
    print(results_df.to_string(index=False))

    return results_df
