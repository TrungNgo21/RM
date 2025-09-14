#!/usr/bin/env python3

import pandas as pd
import numpy as np
from scipy.stats import f_oneway, levene, shapiro
import matplotlib.pyplot as plt
import seaborn as sns

print("=== Simple ANOVA Analysis ===\n")

# Load data
df = pd.read_csv('Heart_Attack.csv')
df.columns = df.columns.str.replace(' ', '_').str.lower()

print("Dataset loaded successfully!")
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}\n")

# Define variables for analysis
continuous_vars = ['age', 'trestbps', 'cholesterol', 'max_heart_rate', 'oldpeak']
categorical_vars = ['target', 'sex', 'chest_pain_type']

print("ANOVA RESULTS:")
print("=" * 50)

results = []

# Perform ANOVA tests
for cont_var in continuous_vars:
    if cont_var in df.columns:
        print(f"\n{cont_var.upper()}:")
        
        for cat_var in categorical_vars:
            if cat_var in df.columns:
                # Get groups
                groups = [group[cont_var].dropna() for name, group in df.groupby(cat_var)]
                
                # Only proceed if we have at least 2 groups with data
                valid_groups = [g for g in groups if len(g) > 0]
                
                if len(valid_groups) >= 2:
                    # Perform ANOVA
                    f_stat, p_value = f_oneway(*valid_groups)
                    
                    # Determine significance
                    sig_level = ""
                    if p_value < 0.001:
                        sig_level = "***"
                    elif p_value < 0.01:
                        sig_level = "**"
                    elif p_value < 0.05:
                        sig_level = "*"
                    
                    print(f"  {cont_var} by {cat_var}: F={f_stat:.3f}, p={p_value:.4f} {sig_level}")
                    
                    results.append({
                        'dependent': cont_var,
                        'independent': cat_var,
                        'f_statistic': f_stat,
                        'p_value': p_value,
                        'significant': p_value < 0.05
                    })

print(f"\n\nSUMMARY:")
print("=" * 30)

significant = [r for r in results if r['significant']]
print(f"Total tests performed: {len(results)}")
print(f"Significant results (p < 0.05): {len(significant)}")

if significant:
    print(f"\nMost significant findings:")
    # Sort by p-value
    significant.sort(key=lambda x: x['p_value'])
    
    for i, result in enumerate(significant[:5], 1):
        print(f"{i}. {result['dependent']} differs by {result['independent']}")
        print(f"   F = {result['f_statistic']:.3f}, p = {result['p_value']:.4f}")

print(f"\nLegend: *** p<0.001, ** p<0.01, * p<0.05")

# Create visualization for top result if available
if significant:
    top_result = significant[0]
    
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x=top_result['independent'], y=top_result['dependent'])
    plt.title(f"Most Significant Result: {top_result['dependent']} by {top_result['independent']}\n"
              f"F = {top_result['f_statistic']:.3f}, p = {top_result['p_value']:.4f}")
    plt.tight_layout()
    plt.savefig('top_anova_result.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Visualization saved as 'top_anova_result.png'")
    plt.close()

print(f"\n✓ ANOVA analysis complete!")
