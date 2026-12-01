import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import urllib.request
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from xgboost import XGBClassifier

# Set plotting style
sns.set_theme(style="whitegrid")

# 1. Load the full balanced dataset sheet directly (with fallback download if not present)
file_path = 'ai4i2020_balanced.xlsx'
if not os.path.exists(file_path):
    print(f"'{file_path}' not found. Downloading the balanced dataset...")
    url = 'https://raw.githubusercontent.com/yury-pazniak/predictive_maintenance/main/ai4i2020_balanced.xlsx'
    try:
        urllib.request.urlretrieve(url, file_path)
        print("Download complete!")
    except Exception as e:
        print(f"Could not download {file_path} automatically. Error: {e}")

df_full = pd.read_excel(file_path, sheet_name='Balanced_All')

# Define target and predictors (excluding torque-related variables)
possible_features = [
    'Type',
    'Air temperature (K)',
    'Process temperature (K)',
    'Rotational speed (rpm)',
    'Tool wear (min)'
]
features = [f for f in possible_features if f in df_full.columns]
target = 'Machine failure'

X = df_full[features].copy()
y = df_full[target].copy()

# One-hot encode Categorical 'Type'
if 'Type' in X.columns:
    X = pd.get_dummies(X, columns=['Type'], drop_first=True)

# 2. PERFORM A TOTALLY RANDOMIZED SPLIT (NO FIXED SEED)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=None, stratify=y
)

# Standardize continuous variables
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# List to hold metrics
fully_dynamic_results = []

# ==========================================
# 1. K-NN
# ==========================================
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
y_pred_knn = knn.predict(X_test_scaled)
fully_dynamic_results.append({
    'Model': '1. K-NN',
    'Accuracy': accuracy_score(y_test, y_pred_knn),
    'Precision': precision_score(y_test, y_pred_knn, zero_division=0),
    'Recall': recall_score(y_test, y_pred_knn),
    'F1-Score': f1_score(y_test, y_pred_knn)
})

# ==========================================
# 2. Decision Tree
# ==========================================
dt = DecisionTreeClassifier(max_depth=4, random_state=None)
dt.fit(X_train_scaled, y_train)
y_pred_dt = dt.predict(X_test_scaled)
fully_dynamic_results.append({
    'Model': '2. Decision Tree',
    'Accuracy': accuracy_score(y_test, y_pred_dt),
    'Precision': precision_score(y_test, y_pred_dt, zero_division=0),
    'Recall': recall_score(y_test, y_pred_dt),
    'F1-Score': f1_score(y_test, y_pred_dt)
})

# ==========================================
# 3. Simple Linear Regression
# ==========================================
X_slr_train = X_train[['Air temperature (K)']]
y_slr_train = X_train['Process temperature (K)']
X_slr_test = X_test[['Air temperature (K)']]
y_slr_test = X_test['Process temperature (K)']

slr = LinearRegression()
slr.fit(X_slr_train, y_slr_train)
y_pred_slr = slr.predict(X_slr_test)
y_pred_slr_bin = (y_pred_slr > np.median(y_pred_slr)).astype(int)
fully_dynamic_results.append({
    'Model': '3. Simple Linear Regression',
    'Accuracy': accuracy_score(y_test, y_pred_slr_bin),
    'Precision': precision_score(y_test, y_pred_slr_bin, zero_division=0),
    'Recall': recall_score(y_test, y_pred_slr_bin),
    'F1-Score': f1_score(y_test, y_pred_slr_bin)
})

# ==========================================
# 4. Neural Network
# ==========================================
model_nn = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(X_train_scaled.shape[1],)),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
model_nn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model_nn.fit(X_train_scaled, y_train, epochs=15, batch_size=32, verbose=0)
y_probs_nn = model_nn.predict(X_test_scaled, verbose=0).flatten()
y_pred_nn = (y_probs_nn >= 0.5).astype(int)
fully_dynamic_results.append({
    'Model': '4. Neural Network (MLP)',
    'Accuracy': accuracy_score(y_test, y_pred_nn),
    'Precision': precision_score(y_test, y_pred_nn, zero_division=0),
    'Recall': recall_score(y_test, y_pred_nn),
    'F1-Score': f1_score(y_test, y_pred_nn)
})

# ==========================================
# 5. XGBoost Classifier
# ==========================================
xgb = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=None, eval_metric='logloss')
xgb.fit(X_train_scaled, y_train)
y_pred_xgb = xgb.predict(X_test_scaled)
fully_dynamic_results.append({
    'Model': '5. XGBoost Classifier',
    'Accuracy': accuracy_score(y_test, y_pred_xgb),
    'Precision': precision_score(y_test, y_pred_xgb, zero_division=0),
    'Recall': recall_score(y_test, y_pred_xgb),
    'F1-Score': f1_score(y_test, y_pred_xgb)
})

# ==========================================
# 6. Random Forest Classifier
# ==========================================
rf = RandomForestClassifier(n_estimators=100, random_state=None)
rf.fit(X_train_scaled, y_train)
y_pred_rf = rf.predict(X_test_scaled)
fully_dynamic_results.append({
    'Model': '6. Random Forest Classifier',
    'Accuracy': accuracy_score(y_test, y_pred_rf),
    'Precision': precision_score(y_test, y_pred_rf, zero_division=0),
    'Recall': recall_score(y_test, y_pred_rf),
    'F1-Score': f1_score(y_test, y_pred_rf)
})

# ==========================================
# 7. Isolation Forest
# ==========================================
if_model = IsolationForest(n_estimators=100, contamination=0.1, random_state=None)
if_model.fit(X_train_scaled)
anomaly_scores = if_model.decision_function(X_test_scaled)
y_pred_if = (anomaly_scores < 0).astype(int)
fully_dynamic_results.append({
    'Model': '7. Isolation Forest',
    'Accuracy': accuracy_score(y_test, y_pred_if),
    'Precision': precision_score(y_test, y_pred_if, zero_division=0),
    'Recall': recall_score(y_test, y_pred_if),
    'F1-Score': f1_score(y_test, y_pred_if)
})

# ==========================================
# 8. RUL Threshold Model
# ==========================================
y_pred_rul = (X_test['Tool wear (min)'] >= 200).astype(int)
fully_dynamic_results.append({
    'Model': '8. RUL Threshold Model',
    'Accuracy': accuracy_score(y_test, y_pred_rul),
    'Precision': precision_score(y_test, y_pred_rul, zero_division=0),
    'Recall': recall_score(y_test, y_pred_rul),
    'F1-Score': f1_score(y_test, y_pred_rul)
})

# ==========================================
# 9. Logistic Regression
# ==========================================
lr = LogisticRegression(random_state=None)
lr.fit(X_train_scaled, y_train)
y_probs_lr = lr.predict_proba(X_test_scaled)[:, 1]
y_pred_lr = (y_probs_lr >= 0.3).astype(int)
fully_dynamic_results.append({
    'Model': '9. Logistic Regression',
    'Accuracy': accuracy_score(y_test, y_pred_lr),
    'Precision': precision_score(y_test, y_pred_lr, zero_division=0),
    'Recall': recall_score(y_test, y_pred_lr),
    'F1-Score': f1_score(y_test, y_pred_lr)
})

# Print completely dynamic outcomes
dynamic_df = pd.DataFrame(fully_dynamic_results)
print("=== FULLY DYNAMIC & RANDOMIZED RUN SUMMARY ===")
display(dynamic_df.style.format({
    'Accuracy': '{:.2%}',
    'Precision': '{:.2%}',
    'Recall': '{:.2%}',
    'F1-Score': '{:.2%}'
}))
