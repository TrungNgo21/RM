import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Load the dataset
df = pd.read_csv('Heart_Attack.csv')

# Create mappings for better visualization
sex_map = {0: 'Female', 1: 'Male'}
cp_map = {1: 'Typical Angina', 2: 'Atypical Angina', 3: 'Non-Angina', 4: 'Asymptomatic'}
fbs_map = {0: 'FBS ≤ 120', 1: 'FBS > 120'}
restecg_map = {0: 'Normal', 1: 'ST Elevation', 2: 'LV Hypertrophy'}
exang_map = {0: 'No', 1: 'Yes'}
slope_map = {1: 'Up Sloping', 2: 'Flat', 3: 'Down Sloping'}
target_map = {0: 'No Heart Disease', 1: 'Heart Disease'}

# Apply mappings
df['sex_label'] = df['sex'].map(sex_map)
df['cp_label'] = df['Chest pain type'].map(cp_map)
df['fbs_label'] = df['fasting blood sugar'].map(fbs_map)
df['restecg_label'] = df['resting ecg'].map(restecg_map)
df['exang_label'] = df['exercise angina'].map(exang_map)
df['slope_label'] = df['ST slope'].map(slope_map)
df['target_label'] = df['target'].map(target_map)

# Set style
plt.style.use('default')
sns.set_palette("husl")

# 1. DISTRIBUTION PLOTS
print("Creating distribution plots...")
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Distribution of Numerical Variables', fontsize=16, fontweight='bold')

numerical_vars = ['age', 'trestbps', 'cholesterol', 'max heart rate', 'oldpeak']
var_names = ['Age', 'Resting BP', 'Cholesterol', 'Max Heart Rate', 'ST Depression']

for i, (var, name) in enumerate(zip(numerical_vars, var_names)):
    row = i // 3
    col = i % 3
    
    # Histogram with KDE
    axes[row, col].hist(df[var], bins=30, alpha=0.7, density=True, color='skyblue', edgecolor='black')
    
    # Add KDE
    df[var].plot.kde(ax=axes[row, col], color='red', linewidth=2)
    
    axes[row, col].set_title(f'{name} Distribution', fontsize=12, fontweight='bold')
    axes[row, col].set_xlabel(name)
    axes[row, col].set_ylabel('Density')
    axes[row, col].grid(True, alpha=0.3)

# Remove empty subplot
axes[1, 2].remove()

plt.tight_layout()
plt.savefig('distribution_plots.png', dpi=300, bbox_inches='tight')
plt.show()

# 2. CORRELATION HEATMAP
print("Creating correlation heatmap...")
plt.figure(figsize=(12, 10))

# Select numerical variables including target
corr_vars = ['age', 'sex', 'Chest pain type', 'trestbps', 'cholesterol', 
             'fasting blood sugar', 'resting ecg', 'max heart rate', 
             'exercise angina', 'oldpeak', 'ST slope', 'target']

correlation_matrix = df[corr_vars].corr()

# Create heatmap
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='RdBu_r', center=0,
            square=True, fmt='.2f', cbar_kws={"shrink": .8})

plt.title('Correlation Matrix of Heart Disease Variables', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. TARGET VARIABLE ANALYSIS
print("Creating target variable analysis plots...")
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Heart Disease Target Variable Analysis', fontsize=16, fontweight='bold')

# Target distribution
target_counts = df['target_label'].value_counts()
colors = ['lightcoral', 'lightblue']
axes[0, 0].pie(target_counts.values, labels=target_counts.index, autopct='%1.1f%%', 
               colors=colors, startangle=90)
axes[0, 0].set_title('Heart Disease Distribution', fontsize=12, fontweight='bold')

# Target by gender
gender_target = pd.crosstab(df['sex_label'], df['target_label'])
gender_target.plot(kind='bar', ax=axes[0, 1], color=colors, alpha=0.8)
axes[0, 1].set_title('Heart Disease by Gender', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Gender')
axes[0, 1].set_ylabel('Count')
axes[0, 1].legend(title='Heart Disease')
axes[0, 1].tick_params(axis='x', rotation=0)

# Target by chest pain type
cp_target = pd.crosstab(df['cp_label'], df['target_label'])
cp_target.plot(kind='bar', ax=axes[1, 0], color=colors, alpha=0.8)
axes[1, 0].set_title('Heart Disease by Chest Pain Type', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Chest Pain Type')
axes[1, 0].set_ylabel('Count')
axes[1, 0].legend(title='Heart Disease')
axes[1, 0].tick_params(axis='x', rotation=45)

# Target by exercise angina
exang_target = pd.crosstab(df['exang_label'], df['target_label'])
exang_target.plot(kind='bar', ax=axes[1, 1], color=colors, alpha=0.8)
axes[1, 1].set_title('Heart Disease by Exercise Angina', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Exercise Induced Angina')
axes[1, 1].set_ylabel('Count')
axes[1, 1].legend(title='Heart Disease')
axes[1, 1].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig('target_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 4. BOX PLOTS FOR NUMERICAL VARIABLES BY TARGET
print("Creating box plots for numerical variables...")
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Distribution of Numerical Variables by Heart Disease Status', fontsize=16, fontweight='bold')

numerical_vars = ['age', 'trestbps', 'cholesterol', 'max heart rate', 'oldpeak']
var_names = ['Age', 'Resting BP', 'Cholesterol', 'Max Heart Rate', 'ST Depression']

for i, (var, name) in enumerate(zip(numerical_vars, var_names)):
    row = i // 3
    col = i % 3
    
    sns.boxplot(data=df, x='target_label', y=var, ax=axes[row, col], palette=['lightcoral', 'lightblue'])
    axes[row, col].set_title(f'{name} by Heart Disease Status', fontsize=12, fontweight='bold')
    axes[row, col].set_xlabel('Heart Disease Status')
    axes[row, col].set_ylabel(name)
    axes[row, col].grid(True, alpha=0.3)

# Remove empty subplot
axes[1, 2].remove()

plt.tight_layout()
plt.savefig('boxplots_by_target.png', dpi=300, bbox_inches='tight')
plt.show()

# 5. AGE ANALYSIS
print("Creating age analysis plots...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Age Analysis in Heart Disease', fontsize=16, fontweight='bold')

# Age distribution by target
for target in [0, 1]:
    subset = df[df['target'] == target]
    axes[0].hist(subset['age'], bins=15, alpha=0.7, 
                label=f'{"Heart Disease" if target == 1 else "No Heart Disease"}',
                color='lightblue' if target == 0 else 'lightcoral')
axes[0].set_title('Age Distribution by Target', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Age')
axes[0].set_ylabel('Frequency')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Age groups analysis
df['age_group'] = pd.cut(df['age'], bins=[0, 40, 50, 60, 70, 100], 
                        labels=['<40', '40-50', '50-60', '60-70', '70+'])
age_group_target = pd.crosstab(df['age_group'], df['target_label'])
age_group_target.plot(kind='bar', ax=axes[1], color=['lightcoral', 'lightblue'], alpha=0.8)
axes[1].set_title('Heart Disease by Age Groups', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Age Group')
axes[1].set_ylabel('Count')
axes[1].legend(title='Heart Disease')
axes[1].tick_params(axis='x', rotation=45)

# Age group proportions
age_group_prop = pd.crosstab(df['age_group'], df['target_label'], normalize='index')
age_group_prop.plot(kind='bar', ax=axes[2], color=['lightcoral', 'lightblue'], alpha=0.8)
axes[2].set_title('Heart Disease Proportion by Age Groups', fontsize=12, fontweight='bold')
axes[2].set_xlabel('Age Group')
axes[2].set_ylabel('Proportion')
axes[2].legend(title='Heart Disease')
axes[2].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('age_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 6. CHEST PAIN AND MAX HEART RATE RELATIONSHIP
print("Creating chest pain and heart rate analysis...")
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle('Chest Pain Type and Max Heart Rate Analysis', fontsize=16, fontweight='bold')

# Chest pain distribution
cp_counts = df['cp_label'].value_counts()
axes[0].pie(cp_counts.values, labels=cp_counts.index, autopct='%1.1f%%', startangle=90)
axes[0].set_title('Distribution of Chest Pain Types', fontsize=12, fontweight='bold')

# Max heart rate by chest pain type
sns.boxplot(data=df, x='cp_label', y='max heart rate', ax=axes[1])
axes[1].set_title('Max Heart Rate by Chest Pain Type', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Chest Pain Type')
axes[1].set_ylabel('Max Heart Rate')
axes[1].tick_params(axis='x', rotation=45)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('chest_pain_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("All visualizations have been created and saved!")
print("Generated files:")
print("- distribution_plots.png")
print("- correlation_heatmap.png") 
print("- target_analysis.png")
print("- boxplots_by_target.png")
print("- age_analysis.png")
print("- chest_pain_analysis.png")
