# Titanic Survival Prediction — Decision Tree Classifier

A structured machine learning project that builds, evaluates, and diagnoses a `DecisionTreeClassifier` on the cleaned Titanic dataset (`titanic_cleaned.csv`), with a focus on understanding model mechanics rather than black-box execution.

## Project Highlights
- **Baseline Benchmark:** Established a majority-class (`0`, Did Not Survive) baseline of **61.45%**.
- **Model Performance:** Trained `DecisionTreeClassifier(max_depth=4, random_state=42)` on the training split only, achieving **78.21%** accuracy on the unseen test set (140 / 179 correct).
- **Error Analysis:** Diagnosed asymmetric errors using a confusion matrix (**TN: 104**, **FP: 6**, **FN: 33**, **TP: 36**), highlighting conservative survivor recall.
- **Overfitting Study:** Swept `max_depth` from `1` to `12`, comparing training vs. test accuracy curves to observe memorization vs. generalization.
- **Feature Interpretability:** Extracted `feature_importances_` to verify which columns drove splits.

## Feature Encoding & Data Integrity
- Copied `X_train` and `X_test` with `.copy()` before encoding so original splits remain unmutated.
- Mapped `sex` with `.map({'female': 0, 'male': 1})` consistently across train and test sets prior to fitting and inference.

## Confusion Matrix Breakdown (179 Test Passengers)
| | Predicted `0` (Died) | Predicted `1` (Survived) |
| :--- | :---: | :---: |
| **Actual `0` (Died)** | 104 (TN) | 6 (FP) |
| **Actual `1` (Survived)** | 33 (FN) | 36 (TP) |

## Feature Importances (`max_depth=4`)
- `sex`: **0.5982**
- `pclass`: **0.2081**
- `age`: **0.1126**
- `fare`: **0.0812**

## Key Limitations & Next Steps
- **Conservative predictions:** Higher False Negatives (33) than False Positives (6) mean the model misses many actual survivors.
- **Single-tree variance:** Deep trees quickly overfit training data; future iterations can explore cross-validation, class weighting, or ensemble models (e.g., Random Forest / Gradient Boosting).
