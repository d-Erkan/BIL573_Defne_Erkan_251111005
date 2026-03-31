# Project Overview
This repository contains a machine learning pipeline designed to predict venture capital startup outcomes (IPO, Acquisition, or Failure) using tabular financial data. Because successful IPOs are extremely rare, the dataset suffers from severe class imbalance. This project explores whether we can solve this by combining unsupervised pattern discovery with a powerful supervised classification model.

### Research Question
Does injecting unsupervised macro-financial profiles (via K-Means clustering) into a cost-sensitive supervised ensemble (XGBoost) improve the prediction of rare IPO events compared to standard baseline models?

### Methods & Technologies Used
Data Preprocessing: Standard Scaling, One-Hot Encoding

Imbalance Handling: Cost-Sensitive Learning (Balanced Sample Weights)

Supervised Baselines (Track A): Logistic Regression, Decision Trees, Random Forest, Neural Networks

Unsupervised Clustering (Track B): K-Means Clustering, Principal Component Analysis (PCA), Hierarchical Clustering (Dendrograms)

Mathematical Validation: Elbow Method, Silhouette Score Optimization, Davies-Bouldin Index

Hybrid Evaluation (Track C): Extreme Gradient Boosting (XGBoost), Ablation Study

# The Notebook

```python
import kagglehub

# Download latest version
path = kagglehub.dataset_download("dhrubangtalukdar/startup-funding-and-outcome-dataset", output_dir="datasets")

print("Path to dataset files:", path)
```

    Path to dataset files: datasets


## Preprocessing Data


```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, f1_score
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA
import xgboost as xgb

# 1. Load Data
df = pd.read_csv(path + '/startup_success_dataset.csv')

# 2. Separate Features and Target
X = df.drop(columns=['outcome'])
y = df['outcome']

# 3. Encode Categorical Variables
label_encoders = {}
for col in X.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

target_encoder = LabelEncoder()
y_encoded = target_encoder.fit_transform(y)

# 4. Scale Numeric Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=50
)

f1_scores = {}
```

    C:\Users\Daphne\AppData\Local\Temp\ipykernel_28648\208053738.py:25: Pandas4Warning: For backward compatibility, 'str' dtypes are included by select_dtypes when 'object' dtype is specified. This behavior is deprecated and will be removed in a future version. Explicitly pass 'str' to `include` to select them, or to `exclude` to remove them and silence this warning.
    See https://pandas.pydata.org/docs/user_guide/migration-3-strings.html#string-migration-select-dtypes for details on how to write code that works with pandas 2 and 3.
      for col in X.select_dtypes(include=['object']).columns:


## RQ1-Baseline Classifiers


```python
# ==========================================
# TRACK A: THE BASELINE CLASSIFIERS (RQ1)
# ==========================================

# --- 1. LOGISTIC REGRESSION (The Linear Baseline) ---
log_reg = LogisticRegression(max_iter=1000, random_state=50)
log_reg.fit(X_train, y_train)
log_preds = log_reg.predict(X_test)

f1_scores['Logistic Regression'] = f1_score(y_test, log_preds, average='macro')
print("--- 1. Logistic Regression ---")
print(classification_report(y_test, log_preds, target_names=target_encoder.classes_))


# --- 2. STANDARD DECISION TREE (The Non-Linear Baseline) ---
tree_model = DecisionTreeClassifier(max_depth=10, random_state=50)
tree_model.fit(X_train, y_train)
tree_preds = tree_model.predict(X_test)

f1_scores['Decision Tree'] = f1_score(y_test, tree_preds, average='macro')
print("\n--- 2. Standard Decision Tree ---")
print(classification_report(y_test, tree_preds, target_names=target_encoder.classes_))


# --- 3. TUNED DECISION TREE (Structural Tuning) ---
# Adding min_samples_leaf prevents hyper-specific rules based on outliers.
tuned_tree_model = DecisionTreeClassifier(max_depth=5, min_samples_leaf=15, random_state=50)
tuned_tree_model.fit(X_train, y_train)
tuned_tree_preds = tuned_tree_model.predict(X_test)

f1_scores['Tuned Decision Tree'] = f1_score(y_test, tuned_tree_preds, average='macro')
print("\n--- 3. Tuned Decision Tree ---")
print(classification_report(y_test, tuned_tree_preds, target_names=target_encoder.classes_))


# --- 4. BALANCED MODELS (Addressing Class Imbalance) ---

# 4A. Balanced Logistic Regression
# Adding class_weight='balanced' forces the model to pay attention to the rare IPOs
bal_log_reg = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=50)
bal_log_reg.fit(X_train, y_train)
bal_log_preds = bal_log_reg.predict(X_test)

f1_scores['Balanced Log Reg'] = f1_score(y_test, bal_log_preds, average='macro')
print("\n--- 4A. Balanced Logistic Regression ---")
print(classification_report(y_test, bal_log_preds, target_names=target_encoder.classes_))

# 4B. Balanced Decision Tree
# We keep the structural tuning, but add the balanced weights
bal_tree_model = DecisionTreeClassifier(max_depth=5, min_samples_leaf=15, class_weight='balanced', random_state=50)
bal_tree_model.fit(X_train, y_train)
bal_tree_preds = bal_tree_model.predict(X_test)

f1_scores['Balanced Decision Tree'] = f1_score(y_test, bal_tree_preds, average='macro')
print("\n--- 4B. Balanced Decision Tree ---")
print(classification_report(y_test, bal_tree_preds, target_names=target_encoder.classes_))
```

    --- 1. Logistic Regression ---
                  precision    recall  f1-score   support
    
     Acquisition       0.72      0.66      0.69      8606
         Failure       0.76      0.83      0.79     10995
             IPO       0.66      0.26      0.37       399
    
        accuracy                           0.74     20000
       macro avg       0.71      0.58      0.62     20000
    weighted avg       0.74      0.74      0.74     20000
    
    
    --- 2. Standard Decision Tree ---
                  precision    recall  f1-score   support
    
     Acquisition       0.69      0.63      0.66      8606
         Failure       0.74      0.81      0.77     10995
             IPO       0.44      0.24      0.31       399
    
        accuracy                           0.72     20000
       macro avg       0.63      0.56      0.58     20000
    weighted avg       0.72      0.72      0.72     20000
    
    
    --- 3. Tuned Decision Tree ---
                  precision    recall  f1-score   support
    
     Acquisition       0.68      0.65      0.66      8606
         Failure       0.74      0.79      0.77     10995
             IPO       0.72      0.08      0.14       399
    
        accuracy                           0.72     20000
       macro avg       0.71      0.51      0.52     20000
    weighted avg       0.72      0.72      0.71     20000
    
    
    --- 4A. Balanced Logistic Regression ---
                  precision    recall  f1-score   support
    
     Acquisition       0.66      0.57      0.61      8606
         Failure       0.78      0.77      0.78     10995
             IPO       0.19      0.85      0.31       399
    
        accuracy                           0.69     20000
       macro avg       0.54      0.73      0.57     20000
    weighted avg       0.72      0.69      0.70     20000
    
    
    --- 4B. Balanced Decision Tree ---
                  precision    recall  f1-score   support
    
     Acquisition       0.64      0.43      0.52      8606
         Failure       0.74      0.80      0.77     10995
             IPO       0.14      0.81      0.23       399
    
        accuracy                           0.64     20000
       macro avg       0.51      0.68      0.51     20000
    weighted avg       0.69      0.64      0.65     20000
    


## Using Advanced Methods (Deep Learning & Random Forest)


```python
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier

# --- 5. DEEP LEARNING BASELINE (Multi-Layer Perceptron) ---
# We use a neural network with 3 hidden layers (100 neurons, 50 neurons, 25 neurons)
# Note: MLP in sklearn does not have a built-in class_weight parameter, 
# so it will likely struggle with the IPO class, proving why we need Track C!
mlp_model = MLPClassifier(hidden_layer_sizes=(100, 50, 25), max_iter=1000, random_state=50)
mlp_model.fit(X_train, y_train)
mlp_preds = mlp_model.predict(X_test)

f1_scores['Deep Learning (MLP)'] = f1_score(y_test, mlp_preds, average='macro')
print("\n--- 5. Deep Learning (Neural Network) ---")
print(classification_report(y_test, mlp_preds, target_names=target_encoder.classes_))


# --- 6. ADVANCED ENSEMBLE BASELINE (Random Forest) ---
# Random Forest builds 100 different decision trees and averages them.
# 'balanced_subsample' calculates weights for every individual tree, making it highly robust.
rf_model = RandomForestClassifier(n_estimators=100, class_weight='balanced_subsample', random_state=50)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)

f1_scores['Random Forest'] = f1_score(y_test, rf_preds, average='macro')
print("\n--- 6. Random Forest (Balanced Ensemble) ---")
print(classification_report(y_test, rf_preds, target_names=target_encoder.classes_))
```

    
    --- 5. Deep Learning (Neural Network) ---
                  precision    recall  f1-score   support
    
     Acquisition       0.68      0.64      0.66      8606
         Failure       0.75      0.79      0.77     10995
             IPO       0.42      0.29      0.34       399
    
        accuracy                           0.72     20000
       macro avg       0.62      0.57      0.59     20000
    weighted avg       0.71      0.72      0.71     20000
    
    
    --- 6. Random Forest (Balanced Ensemble) ---
                  precision    recall  f1-score   support
    
     Acquisition       0.70      0.66      0.68      8606
         Failure       0.75      0.81      0.78     10995
             IPO       0.62      0.15      0.24       399
    
        accuracy                           0.73     20000
       macro avg       0.69      0.54      0.57     20000
    weighted avg       0.73      0.73      0.73     20000
    


## Visualization


```python
# 1. Confusion Matrix for Decision Tree
cm = confusion_matrix(y_test, tree_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=target_encoder.classes_, 
            yticklabels=target_encoder.classes_)
plt.title('Decision Tree Confusion Matrix')
plt.ylabel('Actual Outcome')
plt.xlabel('Predicted Outcome')
plt.show()

# 2. Decision Tree Feature Importance
importance = tree_model.feature_importances_
plt.figure(figsize=(10, 6))
sns.barplot(x=importance, y=X.columns)
plt.title('Decision Tree Feature Importance')
plt.show()
```


    
![png](project_files/project_8_0.png)
    



    
![png](project_files/project_8_1.png)
    



```python
# 1. F1-Score Comparison Bar Chart (Updated for multiple models)
plt.figure(figsize=(12, 6)) # Made the chart wider to fit all models
sns.barplot(x=list(f1_scores.keys()), y=list(f1_scores.values()), palette='magma')
plt.title('Macro F1-Score Comparison: Baselines vs Advanced vs Hybrid')
plt.ylabel('Macro F1-Score')
plt.ylim(0, 1.0)
plt.xticks(rotation=45, ha='right') # Tilts the text so it doesn't overlap!
plt.tight_layout() # Ensures everything fits in the image boundaries
plt.show()
```

    C:\Users\Daphne\AppData\Local\Temp\ipykernel_28648\2689500946.py:3: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `x` variable to `hue` and set `legend=False` for the same effect.
    
      sns.barplot(x=list(f1_scores.keys()), y=list(f1_scores.values()), palette='magma')



    
![png](project_files/project_9_1.png)
    


## RQ2-Clustering


```python
# ==========================================
# TRACK B: UNSUPERVISED CLUSTERING (RQ2)
# ==========================================
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA

print("--- Starting Track B: Clustering ---")

# 1. Isolate ONLY the continuous numeric features to avoid the categorical distance trap
numeric_cols = ['funding_rounds', 'founder_experience_years', 'team_size', 
                'market_size_billion', 'product_traction_users', 
                'burn_rate_million', 'revenue_million']

X_numeric = df[numeric_cols]

# 2. Scale the numeric features 
# (Crucial for distance-based algorithms so Revenue doesn't overpower Team Size)
scaler_num = StandardScaler()
X_numeric_scaled = scaler_num.fit_transform(X_numeric)
# ==========================================
# FINDING OPTIMAL 'k' WITH THE ELBOW METHOD
# ==========================================
wcss = []
k_range = range(1, 11) # Testing 1 through 10 clusters

print("Calculating Elbow Method")

for k in k_range:
    # Run K-Means for each k
    kmeans_temp = KMeans(n_clusters=k, random_state=50, n_init=10)
    kmeans_temp.fit(X_numeric_scaled)
    # append the WCSS (inertia) to our list
    wcss.append(kmeans_temp.inertia_)

# Plot the Elbow Graph
plt.figure(figsize=(10, 6))
sns.lineplot(x=list(k_range), y=wcss, marker='o', color='b')
plt.title('The Elbow Method for Optimal k')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Within-Cluster Sum of Squares (WCSS)')
plt.xticks(k_range)
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()
# --- METHOD 1: K-MEANS CLUSTERING ---
# We hypothesize 3 clusters to mirror the 3 final outcomes
kmeans = KMeans(n_clusters=3, random_state=50, n_init=10)
cluster_labels = kmeans.fit_predict(X_numeric_scaled)

print("K-Means Clustering Complete. Extracted 3 distinct financial profiles.")


# --- VISUALIZATION 1: PCA SCATTER PLOT ---
# We have 7 numeric features, which is 7-dimensional space. 
# PCA crushes this down to 2 dimensions so we can actually graph it.
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_numeric_scaled)

plt.figure(figsize=(10, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=cluster_labels, palette='viridis', s=50, alpha=0.6)
plt.title('K-Means Financial Clusters (PCA Reduced to 2D)')
plt.xlabel('Principal Component 1 (Financial Size/Scale)')
plt.ylabel('Principal Component 2 (Burn/Revenue Velocity)')
plt.legend(title='Discovered Cluster ID')
plt.tight_layout()
plt.show()


# --- METHOD 2: HIERARCHICAL CLUSTERING ---
# Hierarchical clustering requires massive RAM. To prevent your environment 
# from crashing on 100,000 rows, we run the dendrogram on a random sample of 1,000 startups.
subset_X = X_numeric_scaled[:1000]
linked = linkage(subset_X, method='ward') # 'ward' minimizes variance within clusters

# --- VISUALIZATION 2: THE DENDROGRAM ---
plt.figure(figsize=(12, 6))
dendrogram(linked, truncate_mode='lastp', p=30, show_leaf_counts=True)
plt.title('Hierarchical Clustering Dendrogram (Sampled)')
plt.xlabel('Cluster Size / Startup Groupings')
plt.ylabel('Euclidean Distance')
plt.axhline(y=50, color='r', linestyle='--') # Drawing a cut-off line
plt.tight_layout()
plt.show()
```

    --- Starting Track B: Clustering ---
    Calculating Elbow Method (This may take a minute...)



    
![png](project_files/project_11_1.png)
    


    K-Means Clustering Complete. Extracted 3 distinct financial profiles.



    
![png](project_files/project_11_3.png)
    



    
![png](project_files/project_11_4.png)
    



```python
from sklearn.metrics import silhouette_score, davies_bouldin_score

# Calculate Unsupervised Performance Metrics
sil_score = silhouette_score(X_numeric_scaled, cluster_labels)
db_index = davies_bouldin_score(X_numeric_scaled, cluster_labels)

print(f"\n--- Track B Evaluation ---")
print(f"Silhouette Score: {sil_score:.4f}")
print(f"Davies-Bouldin Index: {db_index:.4f}")
```

    
    --- Track B Evaluation ---
    Silhouette Score: 0.1392
    Davies-Bouldin Index: 2.1000


## RQ3-XGBoost Comparisons


```python
# ==========================================
# TRACK C: ORIGINAL XGBOOST vs. DISTANCE HYBRID
# ==========================================
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb
import numpy as np

print("\n--- Running True Ablation Study for XGBoost ---")

# --- 1. SETUP THE K-MEANS DISTANCES (k=3) ---
# We run K-Means with exactly 3 clusters to get the distance matrix
kmeans_3 = KMeans(n_clusters=3, random_state=50, n_init=10)
kmeans_3.fit(X_numeric_scaled)

# The transform() function gives us the exact Euclidean distance 
# from each startup to the 3 centroids (creating 3 new continuous columns)
cluster_distances = kmeans_3.transform(X_numeric_scaled)


# --- 2. CREATE THE TWO DATASETS ---
# Dataset 1: Original Features Only (Already created earlier as X_scaled)
# Dataset 2: Original + 3 Distance Features
X_hybrid_distances = np.column_stack((X_scaled, cluster_distances))

print(f"Original feature count: {X_scaled.shape[1]}")
print(f"Hybrid feature count (with 3 distances): {X_hybrid_distances.shape[1]}")


# --- 3. IDENTICAL TRAIN/TEST SPLITS ---
# We use random_state=50 for both to ensure the models are tested on the exact same startups
X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=50
)

X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(
    X_hybrid_distances, y_encoded, test_size=0.2, random_state=50
)

# Calculate balanced sample weights to handle class imbalance equally for both models
weights_orig = compute_sample_weight(class_weight='balanced', y=y_train_orig)
weights_h = compute_sample_weight(class_weight='balanced', y=y_train_h)


# --- 4. TRAIN MODEL 1: ORIGINAL XGBOOST ---
xgb_original = xgb.XGBClassifier(
    n_estimators=200, 
    max_depth=5, 
    learning_rate=0.1, 
    eval_metric='mlogloss', 
    random_state=50
)
xgb_original.fit(X_train_orig, y_train_orig, sample_weight=weights_orig)
preds_orig = xgb_original.predict(X_test_orig)

# Save the score
f1_scores['Original XGBoost'] = f1_score(y_test_orig, preds_orig, average='macro')

print("\n--- Model 1: Original XGBoost (Baseline Features) ---")
print(classification_report(y_test_orig, preds_orig, target_names=target_encoder.classes_))


# --- 5. TRAIN MODEL 2: HYBRID XGBOOST (3 Distances) ---
xgb_hybrid = xgb.XGBClassifier(
    n_estimators=200, 
    max_depth=5, 
    learning_rate=0.1, 
    eval_metric='mlogloss', 
    random_state=50
)
xgb_hybrid.fit(X_train_h, y_train_h, sample_weight=weights_h)
preds_h = xgb_hybrid.predict(X_test_h)

# Save the score
f1_scores['Hybrid XGBoost (3 Distances)'] = f1_score(y_test_h, preds_h, average='macro')

print("\n--- Model 2: Hybrid XGBoost (Original + 3 Distance Features) ---")
print(classification_report(y_test_h, preds_h, target_names=target_encoder.classes_))


# ==========================================
# FINAL VISUALIZATION: F1-SCORE COMPARISON BAR CHART
# ==========================================
plt.figure(figsize=(12, 6))
sns.barplot(x=list(f1_scores.keys()), y=list(f1_scores.values()), palette='magma')
plt.title('Macro F1-Score Comparison: Ablation Study & Baselines')
plt.ylabel('Macro F1-Score')
plt.ylim(0, 1.0)
plt.xticks(rotation=45, ha='right')
plt.tight_layout() 
plt.show()
```

    
    --- Running True Ablation Study for XGBoost ---
    Original feature count: 10
    Hybrid feature count (with 3 distances): 13
    
    --- Model 1: Original XGBoost (Baseline Features) ---
                  precision    recall  f1-score   support
    
     Acquisition       0.67      0.61      0.63      8606
         Failure       0.79      0.77      0.78     10995
             IPO       0.21      0.75      0.32       399
    
        accuracy                           0.70     20000
       macro avg       0.55      0.71      0.58     20000
    weighted avg       0.72      0.70      0.71     20000
    
    
    --- Model 2: Hybrid XGBoost (Original + 3 Distance Features) ---
                  precision    recall  f1-score   support
    
     Acquisition       0.67      0.61      0.64      8606
         Failure       0.78      0.77      0.78     10995
             IPO       0.22      0.78      0.34       399
    
        accuracy                           0.70     20000
       macro avg       0.56      0.72      0.59     20000
    weighted avg       0.72      0.70      0.71     20000
    


    C:\Users\Daphne\AppData\Local\Temp\ipykernel_28648\164691552.py:85: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `x` variable to `hue` and set `legend=False` for the same effect.
    
      sns.barplot(x=list(f1_scores.keys()), y=list(f1_scores.values()), palette='magma')



    
![png](project_files/project_14_2.png)
    

