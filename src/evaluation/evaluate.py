from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report
)


def evaluate_model(
        model,
        X_test,
        y_test
):

    predictions = model.predict(X_test)

    probabilities = (
        model.predict_proba(X_test)
        [:,1]
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    auc = roc_auc_score(
        y_test,
        probabilities
    )

    print("\n====================")
    print("MODEL RESULTS")
    print("====================")

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"AUC Score : {auc:.4f}"
    )

    print(
        classification_report(
            y_test,
            predictions
        )
    )

    return auc