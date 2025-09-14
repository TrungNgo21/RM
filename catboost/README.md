# CatBoost Heart Disease Classification

This project implements a CatBoost classifier to predict heart disease based on patient medical data. The implementation handles the target variable conversion from multi-class to binary classification, where any "weird" target values (like 2) are converted to 1 (Heart Disease).

## Features

- **Binary Classification**: Converts target variable to 0 (No Heart Disease) and 1 (Heart Disease)
- **Automatic Target Cleaning**: Any non-zero target values are mapped to 1
- **Categorical Feature Handling**: Properly identifies and handles categorical features for CatBoost
- **Comprehensive Evaluation**: Multiple metrics, cross-validation, and visualizations
- **Feature Importance Analysis**: Identifies the most important features for prediction
- **Model Persistence**: Saves trained model for future use

## Dataset

The implementation works with the Heart Attack dataset (`Heart_Attack.csv`) containing:

### Features:
- **age**: Patient age (numerical)
- **sex**: Gender (0 = Female, 1 = Male)
- **Chest pain type**: Type of chest pain (1-4, categorical)
- **trestbps**: Resting blood pressure (numerical)
- **cholesterol**: Serum cholesterol level (numerical)
- **fasting blood sugar**: Binary (0 = ≤120 mg/dl, 1 = >120 mg/dl)
- **resting ecg**: Resting ECG results (0-2, categorical)
- **max heart rate**: Maximum heart rate achieved (numerical)
- **exercise angina**: Exercise induced angina (0 = No, 1 = Yes)
- **oldpeak**: ST depression induced by exercise (numerical)
- **ST slope**: Slope of peak exercise ST segment (1-3, categorical)

### Target:
- **target**: Heart disease diagnosis (converted to binary: 0 = No, 1 = Yes)

## Installation

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Install CatBoost** (if not already installed):
   ```bash
   pip install catboost
   ```

## Usage

### Option 1: Run the Python Script

```bash
python ../catboost_heart_disease_classifier.py
```

### Option 2: Use the Jupyter Notebook

1. Start Jupyter:
   ```bash
   jupyter notebook
   ```

2. Open `catboost.ipynb` and run all cells

### Option 3: Python Import

```python
from catboost import CatBoostClassifier
import pandas as pd

# Load your data
df = pd.read_csv('Heart_Attack.csv')

# Convert target to binary (any non-zero becomes 1)
df['target'] = (df['target'] != 0).astype(int)

# Your implementation here...
```

## Key Implementation Features

### 1. Target Variable Handling
```python
# Convert target to binary: 0 = No Heart Disease, 1 = Heart Disease
# Any value other than 0 becomes 1 (including weird target values like 2)
df['target_binary'] = (df['target'] != 0).astype(int)
```

### 2. Categorical Feature Identification
```python
categorical_features = ['sex', 'Chest pain type', 'fasting blood sugar', 
                       'resting ecg', 'exercise angina', 'ST slope']
numerical_features = ['age', 'trestbps', 'cholesterol', 'max heart rate', 'oldpeak']
```

### 3. CatBoost Configuration
```python
catboost_model = CatBoostClassifier(
    iterations=1000,
    learning_rate=0.1,
    depth=6,
    l2_leaf_reg=3,
    cat_features=categorical_indices,
    random_seed=42,
    eval_metric='AUC',
    od_type='Iter',
    od_wait=50
)
```

## Output Files

The implementation generates:

1. **Model File**: `catboost_heart_disease_model.cbm` - Trained CatBoost model
2. **Feature Importance Plot**: `catboost_feature_importance.png` - Feature importance visualization
3. **Evaluation Plots**: `catboost_evaluation_plots.png` - Confusion matrix, ROC curve, and prediction distribution

## Model Performance Metrics

The implementation provides comprehensive evaluation:

- **Accuracy**: Overall prediction accuracy
- **Precision**: True positive rate among predicted positives
- **Recall**: True positive rate among actual positives
- **F1-Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under the ROC curve
- **Cross-Validation**: 5-fold stratified cross-validation scores

## Example Output

```
FINAL MODEL SUMMARY
============================================================
Model Type: CatBoost Classifier
Test Accuracy: 0.8523
Test AUC: 0.9234
CV AUC: 0.9156 ± 0.0234
Features Used: 11
Training Samples: 1411
Test Samples: 353

Top 3 Most Important Features:
1. max heart rate: 15.23
2. oldpeak: 12.87
3. age: 11.45
```

## Advanced Usage

### Loading a Saved Model
```python
from catboost import CatBoostClassifier

# Load the trained model
model = CatBoostClassifier()
model.load_model('catboost_heart_disease_model.cbm')

# Make predictions
predictions = model.predict(new_data)
probabilities = model.predict_proba(new_data)
```

### Custom Hyperparameters
```python
custom_model = CatBoostClassifier(
    iterations=1500,
    learning_rate=0.05,
    depth=8,
    l2_leaf_reg=5,
    cat_features=categorical_indices,
    random_seed=42
)
```

## Troubleshooting

### Common Issues:

1. **Missing Dependencies**: Install all required packages from `requirements.txt`
2. **Data Path Issues**: Ensure `Heart_Attack.csv` is in the correct directory
3. **Memory Issues**: Reduce `iterations` parameter if running on limited memory
4. **Visualization Issues**: Install matplotlib and seaborn with `pip install matplotlib seaborn`

### Target Variable Issues:

The implementation automatically handles various target values:
- Original targets: 0, 1, 2 → Converted to: 0, 1, 1
- Any non-zero value becomes 1 (Heart Disease)
- Zero remains 0 (No Heart Disease)

## Citation

If you use this implementation, please cite:

```
CatBoost Heart Disease Classification
Implementation for binary heart disease prediction
with automatic target variable conversion
```

## License

This implementation is provided for educational and research purposes.

## Contact

For questions or issues, please refer to the implementation documentation or create an issue in the project repository.

