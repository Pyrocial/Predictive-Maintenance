# Predictive Maintenance: Model Comparison

Nine approaches to predicting machine failure, compared on a balanced version of the AI4I 2020 Predictive Maintenance dataset (UCI). Scores are averaged over 100 random train/test splits.

## Main findings

- **XGBoost and Random Forest performed best and are effectively tied.** XGBoost leads by 0.30 points of mean accuracy (84.60% vs 84.30%). Split by split, XGBoost was more accurate in 45 runs, tied in 24 and behind in 31.
- **Decision Tree is close behind** at 83.54% accuracy. It has the highest mean precision (85.41%) but lower recall (81.16%) than the top two.
- **Logistic Regression catches the most failures** (91.19% recall), but about 44% of its alerts are false alarms (56.27% precision). It uses a 0.3 cutoff, while the Neural Network uses 0.5, so its recall is not a like-for-like comparison.
- **Isolation Forest and the RUL threshold miss most failures**, with 14.16% and 35.94% recall.
- **A single split is not reliable.** Each test set has only 128 rows, and accuracy for the top three models varies by about 3 points (one standard deviation) between splits.

## Results: mean of 100 random splits

| Model | Recall | Accuracy | Precision | F1 |
|---|---|---|---|---|
| XGBoost | 85.05% | **84.60%** | 84.46% | **84.66%** |
| Random Forest | 84.89% | 84.30% | 84.04% | 84.38% |
| Decision Tree | 81.16% | 83.54% | **85.41%** | 83.08% |
| K-NN | 81.20% | 80.74% | 80.56% | 80.80% |
| Neural Network (MLP) | 85.41% | 76.89% | 73.21% | 78.73% |
| RUL Threshold | 35.94% | 63.95% | 81.83% | 49.74% |
| Simple Linear Regression | 60.31% | 61.14% | 61.35% | 60.82% |
| Logistic Regression | **91.19%** | 60.10% | 56.27% | 69.56% |
| Isolation Forest | 14.16% | 53.10% | 64.71% | 23.01% |

Standard deviation across the 100 splits:

| Model | Recall | Accuracy | Precision | F1 |
|---|---|---|---|---|
| XGBoost | 4.45% | 3.02% | 3.87% | 3.03% |
| Random Forest | 4.31% | 3.09% | 3.85% | 3.08% |
| Decision Tree | 5.61% | 3.02% | 3.81% | 3.37% |
| K-NN | 4.91% | 3.55% | 3.84% | 3.60% |
| Neural Network (MLP) | 5.04% | 4.41% | 4.72% | 3.88% |
| RUL Threshold | 5.43% | 3.16% | 6.28% | 5.79% |
| Simple Linear Regression | 4.46% | 4.48% | 4.58% | 4.47% |
| Logistic Regression | 4.13% | 2.93% | 1.94% | 2.12% |
| Isolation Forest | 3.83% | 2.41% | 11.96% | 5.48% |

## Method

- **Data:** sheet `Balanced_All` of `ai4i2020_balanced.xlsx`, 636 rows (318 failures, 318 non-failures). Type H machines were dropped when the dataset was prepared.
- **Target:** `Machine failure` (1 = failure).
- **Features:** air temperature, process temperature, rotational speed, tool wear and machine type (one-hot encoded). Torque-related variables are excluded.
- **Split:** random stratified 80/20 (508 train, 128 test), with a new unseeded split each iteration. All models in an iteration share the same split.
- **Scaling:** features are standardized using the training set only. Simple Linear Regression and the RUL threshold use unscaled values.

## Limitations

- **Balanced data only.** Half of every test set is failures. Where failures are rare, precision would likely be much lower. The workbook's `Realistic_Test` sheet (64 failures in 1,811 rows) was not used, so this has not been measured.
- **Overlapping splits.** All 100 splits are drawn from the same 636 rows, so the standard deviations describe split-to-split variation, not performance on new machines.
- **Not tuned.** Models use the fixed settings in `experiment.py`.
- **Simple Linear Regression is not a failure model.** It predicts process temperature from air temperature, then labels predictions above the median as failures.
- **Isolation Forest is mismatched to this data.** It is set to expect 10% anomalies, but 50% of the rows are failures.
- **RUL Threshold is a fixed rule** (tool wear of at least 200 minutes), not a trained model.
- **Exact numbers will not reproduce**, because no random seed is set.

## Running it

The dataset, `ai4i2020_balanced.xlsx`, is included. Run the commands from the repository folder so the code finds it. If the file is missing, `experiment.py` tries to download it from a third-party repository, and that link has not been verified.

```
pip install pandas numpy matplotlib seaborn scikit-learn xgboost openpyxl jinja2 tensorflow
python run_100_iterations.py experiment.py . results_100_all.csv results_100_means.csv
```

This overwrites the saved 100-iteration results. Run `experiment.py` on its own inside a notebook (Jupyter or Colab), because its last step uses the notebook function `display`.

Run with Python 3.11, pandas 3.1.2, scikit-learn 1.9.1, TensorFlow 2.22.0 and XGBoost 3.2.0.

## Files

| File | Contents |
|---|---|
| `ai4i2020_balanced.xlsx` | Balanced dataset used for all runs (sheet `Balanced_All`) |
| `experiment.py` | One run of all nine models |
| `run_100_iterations.py` | Repeats the experiment 100 times and averages the scores |
| `results.csv` | Scores from one separate run, not part of the 100 |
| `results_100_means.csv` | Mean scores over 100 iterations |
| `results_100_all.csv` | Every model's scores for each iteration |
