#!/usr/bin/env python3

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import f_oneway, kruskal
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.anova import anova_lm
from statsmodels.formula.api import ols
import warnings
warnings.filterwarnings('ignore')

print("=== ANOVA Analysis for Heart Attack Dataset ===\n")

# Load the dataset
df = pd.read_csv('Heart_Attack.csv')

# Clean column names
df.columns = df.columns.str.replace(' ', '_').str.lower()
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}\n")

# Get numerical and categorical columns
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = ['sex', 'chest_pain_type', 'fasting_blood_sugar', 'resting_ecg', 
                   'exercise_angina', 'st_slope', 'target']

print(f"Numerical columns: {numerical_cols}")
print(f"Categorical columns: {categorical_cols}\n")

# Function to perform one-way ANOVA
def perform_anova(data, dependent_var, independent_var):
    """Perform one-way ANOVA test"""
    groups = data.groupby(independent_var)[dependent_var].apply(list)
    
    # Check if we have at least 2 groups
    if len(groups) < 2:
        return None, None, None
    
    # Perform ANOVA
    f_stat, p_value = f_oneway(*groups)
    
    # Calculate effect size (eta-squared)
    ss_between = sum([len(group) * (np.mean(group) - np.mean(data[dependent_var]))**2 
                     for group in groups])
    ss_total = sum([(x - np.mean(data[dependent_var]))**2 for x in data[dependent_var]])
    eta_squared = ss_between / ss_total if ss_total > 0 else 0
    
    return f_stat, p_value, eta_squared

# Function to perform Kruskal-Wallis test (non-parametric alternative)
def perform_kruskal_wallis(data, dependent_var, independent_var):
    """Perform Kruskal-Wallis test (non-parametric ANOVA)"""
    groups = data.groupby(independent_var)[dependent_var].apply(list)
    
    if len(groups) < 2:
        return None, None
    
    h_stat, p_value = kruskal(*groups)
    return h_stat, p_value

print("1. ONE-WAY ANOVA TESTS")
print("=" * 50)

# List of continuous variables to test
continuous_vars = ['age', 'trestbps', 'cholesterol', 'max_heart_rate', 'oldpeak']

# List of categorical variables to group by
grouping_vars = ['target', 'sex', 'chest_pain_type', 'exercise_angina']

anova_results = []

for cont_var in continuous_vars:
    if cont_var in df.columns:
        print(f"\nAnalyzing {cont_var.upper()}:")
        print("-" * 30)
        
        for group_var in grouping_vars:
            if group_var in df.columns:
                # Remove rows with missing values
                clean_data = df[[cont_var, group_var]].dropna()
                
                if len(clean_data) > 0:
                    f_stat, p_val, eta_sq = perform_anova(clean_data, cont_var, group_var)
                    h_stat, kw_p_val = perform_kruskal_wallis(clean_data, cont_var, group_var)
                    
                    if f_stat is not None:
                        significance = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
                        
                        print(f"  {cont_var} by {group_var}:")
                        print(f"    ANOVA: F = {f_stat:.3f}, p = {p_val:.4f} {significance}")
                        print(f"    Effect size (η²) = {eta_sq:.3f}")
                        print(f"    Kruskal-Wallis: H = {h_stat:.3f}, p = {kw_p_val:.4f}")
                        
                        # Store results
                        anova_results.append({
                            'dependent_var': cont_var,
                            'independent_var': group_var,
                            'f_statistic': f_stat,
                            'p_value': p_val,
                            'eta_squared': eta_sq,
                            'significant': p_val < 0.05
                        })

print("\n\n2. TWO-WAY ANOVA EXAMPLE")
print("=" * 50)

# Example: Two-way ANOVA for age by sex and target
if all(col in df.columns for col in ['age', 'sex', 'target']):
    clean_data = df[['age', 'sex', 'target']].dropna()
    
    # Fit the model
    model = ols('age ~ C(sex) + C(target) + C(sex):C(target)', data=clean_data).fit()
    anova_table = anova_lm(model, typ=2)
    
    print("Two-way ANOVA: Age by Sex and Target")
    print(anova_table)

print("\n\n3. SUMMARY OF SIGNIFICANT RESULTS")
print("=" * 50)

significant_results = [r for r in anova_results if r['significant']]

if significant_results:
    # Sort by effect size
    significant_results.sort(key=lambda x: x['eta_squared'], reverse=True)
    
    print(f"Found {len(significant_results)} significant relationships (p < 0.05):\n")
    
    for i, result in enumerate(significant_results, 1):
        effect_size = "Large" if result['eta_squared'] > 0.14 else "Medium" if result['eta_squared'] > 0.06 else "Small"
        print(f"{i}. {result['dependent_var']} by {result['independent_var']}:")
        print(f"   F = {result['f_statistic']:.3f}, p = {result['p_value']:.4f}")
        print(f"   Effect size: {result['eta_squared']:.3f} ({effect_size})")
        print()
else:
    print("No significant relationships found at α = 0.05")

print("\n4. POST-HOC ANALYSIS VISUALIZATION")
print("=" * 50)

# Create boxplots for the most significant results
if significant_results:
    top_results = significant_results[:4]  # Top 4 most significant
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    for i, result in enumerate(top_results):
        if i < 4:
            dep_var = result['dependent_var']
            indep_var = result['independent_var']
            
            sns.boxplot(data=df, x=indep_var, y=dep_var, ax=axes[i])
            axes[i].set_title(f'{dep_var} by {indep_var}\nF = {result["f_statistic"]:.2f}, p = {result["p_value"]:.3f}')
            axes[i].tick_params(axis='x', rotation=45)
    
    # Hide unused subplots
    for i in range(len(top_results), 4):
        axes[i].axis('off')
    
    plt.suptitle('Post-hoc Analysis: Most Significant ANOVA Results', fontsize=16)
    plt.tight_layout()
    plt.savefig('anova_boxplots.png', dpi=300, bbox_inches='tight')
    print("✓ ANOVA boxplots saved as 'anova_boxplots.png'")
    plt.close()

print("\n5. ASSUMPTION CHECKING")
print("=" * 50)

# Check normality for key variables
print("Normality tests (Shapiro-Wilk test, p > 0.05 indicates normality):")
for var in ['age', 'trestbps', 'cholesterol', 'max_heart_rate']:
    if var in df.columns:
        # Take a sample if dataset is large (Shapiro-Wilk has limitations)
        sample_data = df[var].dropna().sample(min(5000, len(df[var].dropna())))
        stat, p_val = stats.shapiro(sample_data)
        normal = "Normal" if p_val > 0.05 else "Not Normal"
        print(f"  {var}: W = {stat:.3f}, p = {p_val:.4f} ({normal})")

print("\n6. EFFECT SIZE INTERPRETATION")
print("=" * 50)
print("Effect Size (η²) Guidelines:")
print("  • Small effect: η² ≈ 0.01-0.06")
print("  • Medium effect: η² ≈ 0.06-0.14") 
print("  • Large effect: η² ≥ 0.14")

print("\n7. RECOMMENDATIONS")
print("=" * 50)
print("Based on the ANOVA results:")
print("• Use parametric ANOVA when normality assumptions are met")
print("• Use Kruskal-Wallis test when data is not normally distributed")
print("• Consider effect sizes, not just p-values, for practical significance")
print("• Perform post-hoc tests (e.g., Tukey HSD) for multiple comparisons")

print("\n✓ ANOVA analysis completed!")
print("Files created:")
print("  - anova_boxplots.png: Visualization of most significant results")
