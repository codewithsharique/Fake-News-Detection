
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_PATH = BASE_DIR / "reports" / "evaluation_report.txt"


def evaluate_model(model, X_test, y_test):

   
    y_pred = model.predict(X_test)

    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

   
    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Real News", "Fake News"],
        zero_division=0
    )

  
    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])

    print("\n===== MODEL EVALUATION =====")
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    print("\n===== CLASSIFICATION REPORT =====")
    print(report)

    print("\n===== CONFUSION MATRIX =====")
    print(matrix)

    
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("FAKE NEWS DETECTION - EVALUATION REPORT\n\n")
        file.write(f"Accuracy  : {accuracy:.4f}\n")
        file.write(f"Precision : {precision:.4f}\n")
        file.write(f"Recall    : {recall:.4f}\n")
        file.write(f"F1 Score  : {f1:.4f}\n\n")
        file.write("CLASSIFICATION REPORT\n")
        file.write(report)
        file.write("\nCONFUSION MATRIX\n")
        file.write(str(matrix))

    print("\nEvaluation report saved at:", REPORT_PATH)
