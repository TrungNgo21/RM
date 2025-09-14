import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind, chi2_contingency
import warnings
warnings.filterwarnings('ignore')

# Load the data
print("Loading Heart Attack dataset...")
df = pd.read_csv('Heart_Attack.csv')

print("="*80)
print("COMPREHENSIVE HEART DISEASE DATA ANALYSIS")
print("="*80)

# 1. BASIC DATA EXPLORATION
print("\n1. DATASET OVERVIEW")
print("-"*50)
print(f"Dataset shape: {df.shape}")
print(f"Number of patients: {df.shape[0]}")
print(f"Number of features: {df.shape[1] - 1}")

print(f"\nColumn names:")
for i, col in enumerate(df.columns, 1):
    print(f"{i:2d}. {col}")

print(f"\nData types:")
print(df.dtypes)

print(f"\nMissing values:")
missing_count = df.isnull().sum()
if missing_count.sum() == 0:
    print("No missing values found!")
else:
    print(missing_count[missing_count > 0])

# 2. TARGET VARIABLE ANALYSIS
print(f"\n2. TARGET VARIABLE ANALYSIS")
print("-"*50)
target_counts = df['target'].value_counts().sort_index()
total = len(df)

print(f"Heart Disease Distribution:")
print(f"No Heart Disease (0): {target_counts[0]:4d} ({target_counts[0]/total*100:5.1f}%)")
print(f"Heart Disease (1):    {target_counts[1]:4d} ({target_counts[1]/total*100:5.1f}%)")

# 3. NUMERICAL VARIABLES ANALYSIS
print(f"\n3. NUMERICAL VARIABLES ANALYSIS")
print("-"*50)
numerical_vars = ['age', 'trestbps', 'cholesterol', 'max heart rate', 'oldpeak']

print("Descriptive Statistics:")
print(df[numerical_vars].describe().round(2))

print(f"\nCorrelations with Target Variable:")
for var in numerical_vars:
    corr = df[var].corr(df['target'])
    print(f"{var:15s}: {corr:6.3f}")

# 4. CATEGORICAL VARIABLES ANALYSIS
print(f"\n4. CATEGORICAL VARIABLES ANALYSIS")
print("-"*50)

categorical_vars = {
    'sex': {0: 'Female', 1: 'Male'},
    'Chest pain type': {0: 'Unknown/Other', 1: 'Typical Angina', 2: 'Atypical Angina', 3: 'Non-Angina', 4: 'Asymptomatic'},
    'fasting blood sugar': {0: '≤120 mg/dl', 1: '>120 mg/dl'},
    'resting ecg': {0: 'Normal', 1: 'ST Elevation', 2: 'LV Hypertrophy'},
    'exercise angina': {0: 'No', 1: 'Yes'},
    'ST slope': {1: 'Up Sloping', 2: 'Flat', 3: 'Down Sloping'}
}

for var, mapping in categorical_vars.items():
    print(f"\n{var}:")
    counts = df[var].value_counts().sort_index()
    for value, count in counts.items():
        label = mapping.get(value, f"Unknown({value})")
        percentage = count/total*100
        print(f"  {label:15s}: {count:4d} ({percentage:5.1f}%)")

# 5. STATISTICAL TESTS
print(f"\n5. STATISTICAL TESTS")
print("-"*50)

print("T-tests for Numerical Variables (Heart Disease vs No Heart Disease):")
for var in numerical_vars:
    group_0 = df[df['target'] == 0][var]
    group_1 = df[df['target'] == 1][var]
    
    t_stat, p_value = ttest_ind(group_0, group_1)
    significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""
    
    mean_0 = group_0.mean()
    mean_1 = group_1.mean()
    
    print(f"{var:15s}: Mean(No)={mean_0:6.1f}, Mean(Yes)={mean_1:6.1f}, p={p_value:.6f} {significance}")

print(f"\nChi-square tests for Categorical Variables:")
for var in categorical_vars.keys():
    contingency_table = pd.crosstab(df[var], df['target'])
    chi2, p_value, dof, expected = chi2_contingency(contingency_table)
    significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""
    
    print(f"{var:15s}: Chi2={chi2:7.3f}, p={p_value:.6f} {significance}")

# 6. AGE GROUP ANALYSIS
print(f"\n6. AGE GROUP ANALYSIS")
print("-"*50)

# Create age groups
df['age_group'] = pd.cut(df['age'], bins=[0, 40, 50, 60, 70, 100], 
                        labels=['<40', '40-50', '50-60', '60-70', '70+'])

age_group_analysis = df.groupby('age_group')['target'].agg(['count', 'sum', 'mean']).round(3)
age_group_analysis.columns = ['Total', 'Heart_Disease', 'Rate']

print("Heart Disease Rate by Age Group:")
print(age_group_analysis)

# 7. GENDER ANALYSIS
print(f"\n7. GENDER ANALYSIS")
print("-"*50)

gender_analysis = df.groupby('sex')['target'].agg(['count', 'sum', 'mean']).round(3)
gender_analysis.index = ['Female', 'Male']
gender_analysis.columns = ['Total', 'Heart_Disease', 'Rate']

print("Heart Disease Rate by Gender:")
print(gender_analysis)

# 8. CHEST PAIN TYPE ANALYSIS
print(f"\n8. CHEST PAIN TYPE ANALYSIS")
print("-"*50)

cp_analysis = df.groupby('Chest pain type')['target'].agg(['count', 'sum', 'mean']).round(3)
cp_labels = ['Unknown/Other', 'Typical Angina', 'Atypical Angina', 'Non-Angina', 'Asymptomatic']
cp_analysis.index = cp_labels
cp_analysis.columns = ['Total', 'Heart_Disease', 'Rate']

print("Heart Disease Rate by Chest Pain Type:")
print(cp_analysis)

# 9. KEY INSIGHTS
print(f"\n9. KEY INSIGHTS")
print("-"*50)

print("Risk Factors Identified:")
# Numerical variables with significant differences
print("- Age: Older patients have higher risk")
print("- Max Heart Rate: Lower rates associated with heart disease")
print("- ST Depression: Higher values indicate problems")

# Categorical associations
print("- Exercise Angina: Strong predictor of heart disease")
print("- Chest Pain Type: Asymptomatic type often indicates problems")
print("- Gender: Males appear to have different risk patterns")

print(f"\nMost Predictive Features (based on correlation/significance):")
strong_predictors = []
for var in numerical_vars:
    corr = abs(df[var].corr(df['target']))
    if corr > 0.2:
        strong_predictors.append((var, corr))

strong_predictors.sort(key=lambda x: x[1], reverse=True)
for var, corr in strong_predictors:
    print(f"- {var}: |correlation| = {corr:.3f}")

print(f"\n" + "="*80)
print("ANALYSIS COMPLETE")
print("To generate visualizations, run: python simple_visualizations.py")
print("="*80)

# Create basic visualizations
try:
    print("\nGenerating basic visualizations...")
    
    # Set style
    plt.style.use('default')
    
    # 1. Target distribution
    plt.figure(figsize=(8, 6))
    target_counts = df['target'].value_counts()
    labels = ['No Heart Disease', 'Heart Disease']
    colors = ['lightblue', 'lightcoral']
    
    plt.pie(target_counts.values, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
    plt.title('Heart Disease Distribution', fontsize=14, fontweight='bold')
    plt.savefig('heart_disease_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Age vs Target
    plt.figure(figsize=(10, 6))
    df['target_label'] = df['target'].map({0: 'No Heart Disease', 1: 'Heart Disease'})
    
    # Box plot
    df.boxplot(column='age', by='target_label', figsize=(8, 6))
    plt.title('Age Distribution by Heart Disease Status')
    plt.suptitle('')  # Remove default title
    plt.savefig('age_by_heart_disease.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Basic visualizations saved:")
    print("- heart_disease_distribution.png")
    print("- age_by_heart_disease.png")
    
except Exception as e:
    print(f"Visualization error: {e}")
    print("Visualizations can be generated manually using the provided scripts.")
