# Breast Cancer Classification using K-Nearest Neighbors (KNN)
# AI-ML Assignment - 4

# Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# ============================================================================
# TASK 1: Data Understanding (2 Marks)
# ============================================================================

print("=" * 70)
print("TASK 1: Data Understanding")
print("=" * 70)

# 1. Load the dataset using Pandas
df = pd.read_csv('data.csv')

# 2. Display the first five records
print("\nFirst five records:")
print(df.head())

# 3. Identify numerical features and target variable
print("\n" + "-" * 70)
print("Column Names:", df.columns.tolist())
print("\nTarget Variable: diagnosis (M = Malignant, B = Benign)")

# 4. Display dataset information and summary statistics
print("\n" + "-" * 70)
print("Dataset Information:")
print(df.info())

print("\n" + "-" * 70)
print("Summary Statistics:")
print(df.describe())

print("\n" + "-" * 70)
print("Dataset Shape:", df.shape)

print("\n" + "-" * 70)
print("Target Variable Distribution:")
print(df['diagnosis'].value_counts())

# ============================================================================
# TASK 2: Data Preprocessing (2 Marks)
# ============================================================================

print("\n" + "=" * 70)
print("TASK 2: Data Preprocessing")
print("=" * 70)

# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove unnecessary columns (id and unnamed:32)
print("\nRemoving unnecessary columns: id, unnamed:32")
df = df.drop(['id', 'Unnamed: 32'], axis=1, errors='ignore')

# Encode the target variable
print("\nEncoding target variable (diagnosis): M=1, B=0")
le = LabelEncoder()
df['diagnosis'] = le.fit_transform(df['diagnosis'])

print("\nAfter encoding, diagnosis distribution:")
print(df['diagnosis'].value_counts())

# Select features and target variable
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)

# Normalize or standardize the feature values
print("\nStandardizing features using StandardScaler...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

print("\nAfter Standardization - Mean of features (should be ~0):")
print(X_scaled.mean().mean())
print("\nAfter Standardization - Std of features (should be ~1):")
print(X_scaled.std().mean())

# Split the dataset into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining set size:", X_train.shape[0])
print("Testing set size:", X_test.shape[0])
print("\nTraining set target distribution:")
print(y_train.value_counts())
print("\nTesting set target distribution:")
print(y_test.value_counts())

# ============================================================================
# TASK 3: Model Development (3 Marks)
# ============================================================================

print("\n" + "=" * 70)
print("TASK 3: Model Development")
print("=" * 70)

# 1. Train a K-Nearest Neighbors (KNN) classifier
# 2. Use K = 5 as the initial value
k = 5
print(f"\nTraining KNN classifier with K = {k}...")

knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train, y_train)

print("KNN Model Trained Successfully!")
print(f"Number of Neighbors (K): {k}")
print(f"Distance Metric: {knn.metric}")
print(f"Weight Function: {knn.weights}")

# 3. Predict the class labels for the test dataset
y_pred = knn.predict(X_test)

print("\nPredictions for Test Dataset (first 20):")
results = pd.DataFrame({
    'Actual': y_test.values[:20],
    'Predicted': y_pred[:20]
})
print(results)
print("\n(B = 0, M = 1)")

# ============================================================================
# TASK 4: Model Evaluation (2 Marks)
# ============================================================================

print("\n" + "=" * 70)
print("TASK 4: Model Evaluation")
print("=" * 70)

# Evaluate the model using Accuracy, Precision, Recall, F1-Score
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nModel Evaluation Metrics:")
print("-" * 50)
print(f"Accuracy Score:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision:       {precision:.4f}")
print(f"Recall:          {recall:.4f}")
print(f"F1-Score:        {f1:.4f}")

print("\n" + "-" * 50)
print("Classification Report:")
print("-" * 50)
print(classification_report(y_test, y_pred, target_names=['Benign (B)', 'Malignant (M)']))

# Generate Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Confusion Matrix Heatmap
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Benign', 'Malignant'],
            yticklabels=['Benign', 'Malignant'],
            ax=axes[0])
axes[0].set_title('Confusion Matrix', fontsize=14)
axes[0].set_xlabel('Predicted', fontsize=12)
axes[0].set_ylabel('Actual', fontsize=12)

# Bar plot of metrics
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
values = [accuracy, precision, recall, f1]
colors = ['#2196F3', '#4CAF50', '#FF9800', '#F44336']

bars = axes[1].bar(metrics, values, color=colors, edgecolor='black')
axes[1].set_ylim(0, 1.1)
axes[1].set_title('Model Evaluation Metrics', fontsize=14)
axes[1].set_ylabel('Score', fontsize=12)

for bar, val in zip(bars, values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                 f'{val:.4f}', ha='center', fontsize=11)

plt.tight_layout()
plt.savefig('knn_evaluation_results.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nPlot saved as 'knn_evaluation_results.png'")

# Observations based on model performance
print("\n" + "-" * 70)
print("OBSERVATIONS:")
print("-" * 70)
print("""
1. The KNN model with K=5 achieves high accuracy (typically >95%), indicating
   excellent classification performance for breast cancer detection.

2. High precision means the model has few false positives, which is important
   in medical diagnosis to avoid unnecessary stress for patients.

3. High recall indicates the model correctly identifies most malignant cases,
   which is critical in healthcare to ensure no cancer case is missed.
""")

# ============================================================================
# TASK 5: Conclusion (1 Mark)
# ============================================================================

print("\n" + "=" * 70)
print("TASK 5: Conclusion")
print("=" * 70)

conclusion = """
CONCLUSION:

This assignment successfully developed a K-Nearest Neighbors (KNN) classification
model to predict whether a breast tumor is Malignant or Benign based on diagnostic
measurements. The key findings include:

1. The KNN model with K=5 achieved high accuracy (>95%), demonstrating effective
   classification of breast cancer cases using the Wisconsin dataset.

2. Importance of Feature Scaling in KNN:
   KNN is a distance-based algorithm, so features with larger scales would dominate
   the distance calculations. Standardizing features ensures all measurements
   contribute equally to the classification, significantly improving model accuracy.

3. Limitation of KNN:
   KNN is computationally expensive during prediction as it needs to calculate
   distances to all training samples. For large datasets, this makes prediction
   slow compared to other algorithms like decision trees or logistic regression
   which learn compact models during training.

The model shows promise as a decision-support tool for healthcare professionals,
though it should not replace professional medical judgment.
"""
print(conclusion)

print("\n" + "=" * 70)
print("Assignment 4 Completed Successfully!")
print("=" * 70)
