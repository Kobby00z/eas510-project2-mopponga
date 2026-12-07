import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from config import RANDOM_STATE, N_ESTIMATORS, MAX_ITER, CLASS_LABELS

def run_models(
    X_goals_train, X_goals_test,
    X_xg_train, X_xg_test,
    y_train, y_test, results_folder
):
    print("\nEstablishing the majority class baseline:")
    majority_class = y_train.value_counts().idxmax()
    print("Majority class:", majority_class)
    baseline_predictions = [majority_class] * len(y_test)
    print("Number of baseline predictions:", len(baseline_predictions))

    print("First 10 baseline predictions:")
    print(baseline_predictions[:10])


    print("\nEvaluating majority class baseline:")
    baseline_accuracy = accuracy_score(y_test, baseline_predictions)

    baseline_f1 = f1_score(y_test, baseline_predictions, average="macro", zero_division=0)

    print("Baseline accuracy:", round(baseline_accuracy, 4))
    print("Baseline macro F1-score:", round(baseline_f1,4))


    print("\nBaseline confusion matrix:")
    class_labels = CLASS_LABELS
    baseline_cm = confusion_matrix(y_test, baseline_predictions, labels=class_labels)

    print("Class order:", class_labels)
    print(baseline_cm)



    print("\nTraining logistic regression for the actual goals:")

    goals_lr = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=MAX_ITER, random_state=RANDOM_STATE))])

    goals_lr.fit(X_goals_train, y_train)
    print("Actual goals logistic regression training complete")


    print("\nGenerating the actual goals model predictions:")
    goals_lr_predictions = goals_lr.predict(X_goals_test)
    print("Number of predictions:", len(goals_lr_predictions))
    print("first 10 predictions:")
    print(goals_lr_predictions[:10])

    print("\nPredicted outcome distribution:")
    print(pd.Series(goals_lr_predictions).value_counts())

    print("\nEvaluating actual goals logistic regression:")
    goals_lr_accuracy = accuracy_score(y_test, goals_lr_predictions)

    goals_lr_f1 = f1_score(y_test, goals_lr_predictions, average="macro", zero_division=0)

    print("Actual goals logistic regression accuracy:", round(goals_lr_accuracy, 4))
    print("Actual goals logistic regression macro f1 score:", round(goals_lr_f1, 4))

    print("\nConfusion matrix for actual goals logisti regression:")
    goals_lr_cm = confusion_matrix(y_test, goals_lr_predictions, labels=class_labels)
    print("Class order:", class_labels)
    print(goals_lr_cm)


    print("\nTraining xG logistic regression model:")
    xg_lr = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=MAX_ITER, random_state=RANDOM_STATE))])
    xg_lr.fit(X_xg_train, y_train)
    print("Expected goals logistic regression training is complete")

    print("\nGenerating xG model predictions:")
    xg_lr_predictions = xg_lr.predict(X_xg_test)
    print("Number of predictions:", len(xg_lr_predictions))
    print("First 10 preditions:")
    print(xg_lr_predictions[:10])
    print("\nPredicted outcome distribution:")
    print(pd.Series(xg_lr_predictions).value_counts())

    print("\nEvaluating xg logistic regression:")
    xg_lr_accuracy = accuracy_score(y_test, xg_lr_predictions)

    xg_lr_f1 = f1_score(y_test, xg_lr_predictions, average="macro",zero_division=0)
    print("xG logistic regression accuracy:", round(xg_lr_accuracy,4))
    print("xG logistic regression macro f1 score:", round(xg_lr_f1, 4))

    print("\nExpecred goals logistic regression confusion matrix:")
    xg_lr_cm = confusion_matrix(y_test, xg_lr_predictions, labels=class_labels)
    print("Class order:", class_labels)
    print(xg_lr_cm)

    print("\nLogistic regression results comparison:")
    lr_results = pd.DataFrame({"Model": ["Majority class baseline","Logistic regression for goals", "Logistic regression for xG"], "Accuracy": [baseline_accuracy, goals_lr_accuracy, xg_lr_accuracy], "Macro F1":[baseline_f1, goals_lr_f1, xg_lr_f1]})
    print(lr_results.round(4).to_string(index=False))


    goals_rf = RandomForestClassifier(
        n_estimators = N_ESTIMATORS,
        random_state = RANDOM_STATE
    )
    goals_rf.fit(X_goals_train, y_train)
    print("\nGoals random forest model trained successfully.")

    ####  random forest classifier predictions next
    goals_rf_predictions = goals_rf.predict(X_goals_test)
    print("\nGoals random forest predictions:")
    print(goals_rf_predictions[:10])
    print("\nNumber of predictions:")
    print(len(goals_rf_predictions))
    print("\nGoals random forest predictino distribution:")
    print(pd.Series(goals_rf_predictions).value_counts())

    goals_rf_accuracy = accuracy_score(
        y_test, goals_rf_predictions
    )

    goals_rf_f1 = f1_score(
        y_test, goals_rf_predictions, average="macro",zero_division=0)
    print("\nGoals random forest evaluation:")
    print("Accuracy:", round(goals_rf_accuracy, 4))
    print("Macro F1:", round(goals_rf_f1, 4))

    goals_rf_conmatrix = confusion_matrix(y_test, goals_rf_predictions, labels=class_labels)

    print("\nGoals random forest confusion matrix:")
    print("Class order:", class_labels)
    print(goals_rf_conmatrix)


    xg_rf = RandomForestClassifier(
        n_estimators = N_ESTIMATORS, random_state = RANDOM_STATE)
    xg_rf.fit(X_xg_train, y_train)
    xg_rf_predictions = xg_rf.predict(X_xg_test)
    print("\nxG random forest predictions:")
    print(xg_rf_predictions[:10])

    print("\nNumber of predictions:")
    print(len(xg_rf_predictions))
    print("\nxG random forest prediction distribution:")
    print(pd.Series(xg_rf_predictions).value_counts())

    xg_rf_accuracy = accuracy_score(y_test, xg_rf_predictions)
    xg_rf_f1 = f1_score(y_test, xg_rf_predictions, average="macro", zero_division=0)
    print("\nxG random forest evaluation:")
    print("Accuracy:", round(xg_rf_accuracy,4))
    print("Macro F1:", round(xg_rf_f1,4))

    xg_rf_cm = confusion_matrix(y_test, xg_rf_predictions, labels=class_labels)
    print("\nxG random forest confusion matrix:")
    print("Class order:", class_labels)
    print(xg_rf_cm)


    rf_results = pd.DataFrame({"Model": ["Majority class baseline", "Random forest for goals", "Random forest for xG"], "Accuracy": [baseline_accuracy, goals_rf_accuracy, xg_rf_accuracy], "macro F1": [baseline_f1, goals_rf_f1, xg_rf_f1]})
    print("\nRandom forest results comparison:")
    print(rf_results.round(4).to_string(index=False))

    final_results = pd.DataFrame({"Model": ["Majority class baseline", "Logistic regression for goals", "Logistic regression for xG", "Random forest for goals", "Random forest for xG"], "Accuracy": [baseline_accuracy, goals_lr_accuracy, xg_lr_accuracy, goals_rf_accuracy, xg_rf_accuracy], "Macro F1": [baseline_f1, goals_lr_f1, xg_lr_f1, goals_rf_f1, xg_rf_f1]})
    print("\nFinal model results comparison:")
    print(final_results.round(4).to_string(index=False))

    lr_accuracy_improvement = (xg_lr_accuracy - goals_lr_accuracy) * 100
    lr_f1_improvement = xg_lr_f1 - goals_lr_f1

    rf_accuracy_improvement = (xg_rf_accuracy - goals_rf_accuracy) * 100
    rf_f1_improvement = xg_rf_f1 - goals_rf_f1

    print("\nPerformance improvements from using xG:")
    print("\nLogistic Regression:")
    print("Accuracy improvement:", round(lr_accuracy_improvement, 2), "percentage points")
    print("Macro F1 improvement:", round(lr_f1_improvement, 4))

    print("\nRandom forest:")
    print("Accuracy improvement:", round(rf_accuracy_improvement, 2), "percentage points")
    print("Macro F1 improvement:", round(rf_f1_improvement, 4))


    results_folder.mkdir(parents=True, exist_ok=True)
    final_results.to_csv(
        results_folder / "model_comparison.csv", index=False)


    confusion_matrices = {"baseline": baseline_cm, "goals_lr": goals_lr_cm, "xg_lr": xg_lr_cm, "goals_rf": goals_rf_conmatrix, "xg_rf": xg_rf_cm}
    for model_name, matrix in confusion_matrices.items():
        matrix_df = pd.DataFrame( matrix, index=class_labels, columns=class_labels)
        matrix_df.to_csv(results_folder / f"{model_name}_confusion_matrix.csv", index_label="Actual/Predicted")



    improvement_results = pd.DataFrame({
        "Algorithm": [
            "Logistic regression",
            "Random forest"
        ],
        "Accuracy improvement (percentage points)": [
            lr_accuracy_improvement,
            rf_accuracy_improvement
        ],
        "Macro F1 improvement": [ lr_f1_improvement, rf_f1_improvement ]
    })

    improvement_results.to_csv(
        results_folder / "xg_improvements.csv", index=False
    )

    print("\nxG performance improvements saved")
