import pandas as pd


def show_feature_importance(model, feature_names):

    importance = model.feature_importances_

    result = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    result = result.sort_values(
        by="Importance",
        ascending=False
    )

    print("\n====================")
    print("TOP FEATURES")
    print("====================")

    print(result)