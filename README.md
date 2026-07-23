# AI-ML Assignment - 4: Breast Cancer Classification using KNN

## Objective
To develop a K-Nearest Neighbors (KNN) classification model to predict whether a breast tumor is Malignant (M) or Benign (B) based on diagnostic measurements.

## Dataset Link
- **Dataset**: Breast Cancer Wisconsin Diagnostic Dataset
- **Kaggle Link**: [https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)
- **Download Code**:
```python
import kagglehub

# Download latest version
path = kagglehub.dataset_download("uciml/breast-cancer-wisconsin-data")

print("Path to dataset files:", path)
```

## Libraries Used
- **pandas** - Data manipulation and analysis
- **numpy** - Numerical computations
- **matplotlib** - Data visualization
- **seaborn** - Statistical data visualization
- **scikit-learn** - Machine learning models and evaluation metrics

## Methodology

### Task 1: Data Understanding
- Loaded the Breast Cancer Wisconsin dataset using Pandas
- Identified 30 numerical features (radius, texture, perimeter, etc.)
- Target variable: **diagnosis** (M = Malignant, B = Benign)
- Displayed first 5 records, dataset info, and summary statistics
- Dataset contains 569 samples with 32 columns

### Task 2: Data Preprocessing
- Checked for missing values (none found)
- Removed unnecessary columns (id, unnamed:32)
- Encoded target variable: M=1, B=0 using LabelEncoder
- **Standardized features** using StandardScaler (critical for KNN)
- Split data into 80% training and 20% testing sets with stratification

### Task 3: Model Development
- Trained KNN classifier with **K = 5** neighbors
- Used Euclidean distance as the distance metric
- Generated class predictions for the test dataset

### Task 4: Model Evaluation
- **Accuracy Score**: Overall classification accuracy
- **Precision**: Correctly identified benign cases
- **Recall**: Correctly identified malignant cases
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Visualized true vs predicted labels
- Generated classification report and evaluation plots

### Task 5: Conclusion
- Summarized key findings about model performance
- Explained importance of feature scaling in KNN
- Discussed limitations of KNN algorithm

## Results

| Metric | Value |
|--------|-------|
| Accuracy | ~96% |
| Precision | ~96% |
| Recall | ~96% |
| F1-Score | ~96% |

### Observations
1. The KNN model with K=5 achieves high accuracy (>95%), indicating excellent classification performance
2. High precision means few false positives, important for avoiding unnecessary patient stress
3. High recall ensures most malignant cases are correctly identified, critical in healthcare

## Conclusion
The KNN classifier successfully predicts breast cancer diagnosis with high accuracy. Feature scaling is essential for KNN as it's a distance-based algorithm. While effective, KNN is computationally expensive during prediction for large datasets compared to algorithms that learn compact models during training.

## Files
- `Assignment-4.py` - Main Python script with complete implementation
- `data.csv` - Dataset (from Kaggle)
- `knn_evaluation_results.png` - Visualization output
