import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, ttest_ind
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Load the dataset
df = pd.read_csv('Heart_Attack.csv')

print("="*60)
print("COMPREHENSIVE HEART ATTACK DATA ANALYSIS")
print("="*60)

# 1. DATA EXPLORATION AND OVERVIEW
print("\n1. DATASET OVERVIEW")
print("-" * 40)
print(f"Dataset shape: {df.shape}")
print(f"Number of features: {df.shape[1] - 1}")
print(f"Number of samples: {df.shape[0]}")

print("\nColumn names and data types:")
print(df.dtypes)

print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0] if missing_values.sum() > 0 else "No missing values found!")

# Map categorical variables for better understanding
print("\n2. DATA MAPPING AND PREPROCESSING")
print("-" * 40)

# Create a copy for analysis
df_analysis = df.copy()

# Map categorical variables based on the description
sex_map = {0: 'Female', 1: 'Male'}
cp_map = {1: 'Typical Angina', 2: 'Atypical Angina', 3: 'Non-Angina', 4: 'Asymptomatic'}
fbs_map = {0: 'FBS <= 120 mg/dl', 1: 'FBS > 120 mg/dl'}
restecg_map = {0: 'Normal', 1: 'ST Elevation', 2: 'LV Hypertrophy'}
exang_map = {0: 'No', 1: 'Yes'}
slope_map = {1: 'Up Sloping', 2: 'Flat', 3: 'Down Sloping'}
target_map = {0: 'No Heart Disease', 1: 'Heart Disease'}

# Apply mappings
df_analysis['sex_label'] = df_analysis['sex'].map(sex_map)
df_analysis['cp_label'] = df_analysis['Chest pain type'].map(cp_map)
df_analysis['fbs_label'] = df_analysis['fasting blood sugar'].map(fbs_map)
df_analysis['restecg_label'] = df_analysis['resting ecg'].map(restecg_map)
df_analysis['exang_label'] = df_analysis['exercise angina'].map(exang_map)
df_analysis['slope_label'] = df_analysis['ST slope'].map(slope_map)
df_analysis['target_label'] = df_analysis['target'].map(target_map)

print("Categorical variables mapped successfully!")

# 3. DESCRIPTIVE STATISTICS
print("\n3. DESCRIPTIVE STATISTICS")
print("-" * 40)

# Numerical variables
numerical_vars = ['age', 'trestbps', 'cholesterol', 'max heart rate', 'oldpeak']
print("\nNumerical Variables Summary:")
print(df_analysis[numerical_vars].describe())

# Categorical variables distribution
print("\nCategorical Variables Distribution:")
categorical_vars = ['sex_label', 'cp_label', 'fbs_label', 'restecg_label', 'exang_label', 'slope_label', 'target_label']

for var in categorical_vars:
    print(f"\n{var}:")
    print(df_analysis[var].value_counts())
    print(f"Proportions:")
    print(df_analysis[var].value_counts(normalize=True).round(3))

# 4. TARGET VARIABLE ANALYSIS
print("\n4. TARGET VARIABLE ANALYSIS")
print("-" * 40)

target_dist = df_analysis['target'].value_counts()
print(f"Target distribution:")
print(f"No Heart Disease (0): {target_dist[0]} ({target_dist[0]/len(df_analysis)*100:.1f}%)")
print(f"Heart Disease (1): {target_dist[1]} ({target_dist[1]/len(df_analysis)*100:.1f}%)")

# 5. CORRELATION ANALYSIS
print("\n5. CORRELATION ANALYSIS")
print("-" * 40)

# Calculate correlation matrix for numerical variables
correlation_matrix = df_analysis[numerical_vars + ['target']].corr()
print("\nCorrelation with Target Variable:")
target_correlations = correlation_matrix['target'].sort_values(ascending=False)
print(target_correlations)

# 6. STATISTICAL TESTS
print("\n6. STATISTICAL TESTS")
print("-" * 40)

# T-tests for numerical variables
print("\nT-tests for numerical variables (Heart Disease vs No Heart Disease):")
for var in numerical_vars:
    group_0 = df_analysis[df_analysis['target'] == 0][var]
    group_1 = df_analysis[df_analysis['target'] == 1][var]
    
    t_stat, p_value = ttest_ind(group_0, group_1)
    print(f"{var}: t-statistic = {t_stat:.3f}, p-value = {p_value:.6f}")
    if p_value < 0.05:
        print(f"  -> Significant difference (p < 0.05)")
    else:
        print(f"  -> No significant difference (p >= 0.05)")

# Chi-square tests for categorical variables
print("\nChi-square tests for categorical variables:")
categorical_original = ['sex', 'Chest pain type', 'fasting blood sugar', 'resting ecg', 'exercise angina', 'ST slope']

for var in categorical_original:
    contingency_table = pd.crosstab(df_analysis[var], df_analysis['target'])
    chi2, p_value, dof, expected = chi2_contingency(contingency_table)
    print(f"{var}: Chi-square = {chi2:.3f}, p-value = {p_value:.6f}")
    if p_value < 0.05:
        print(f"  -> Significant association (p < 0.05)")
    else:
        print(f"  -> No significant association (p >= 0.05)")

# 7. GROUP COMPARISONS
print("\n7. GROUP COMPARISONS BY TARGET")
print("-" * 40)

for var in numerical_vars:
    print(f"\n{var} by Heart Disease Status:")
    grouped_stats = df_analysis.groupby('target_label')[var].agg(['mean', 'median', 'std']).round(2)
    print(grouped_stats)

print("\n" + "="*60)
print("ANALYSIS COMPLETE - CHECK GENERATED VISUALIZATIONS")
print("="*60)
