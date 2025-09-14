#!/usr/bin/env python3

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load the data
print("Loading Heart Attack dataset...")
df = pd.read_csv('../Heart_Attack.csv')

print(f"Dataset shape: {df.shape}")

# Use the correct column names
# st_slope_col = 'ST slope'
oldpeak_col = 'oldpeak'
cp_col = 'Chest pain type'

print(f"\nUsing columns:")
print(f"X-axis (CP): {cp_col}")
# print(f"Y-axis (ST Slope): {st_slope_col}")
print(f"Y-axis (Oldpeak): {oldpeak_col}")
print(f"Color (Target): target")

# Check unique values
print(f"\n{cp_col} unique values: {sorted(df[cp_col].unique())}")
print(f"{oldpeak_col} unique values: {sorted(df[oldpeak_col].unique())}")
print(f"Target unique values: {sorted(df['target'].unique())}")

# Set style
plt.style.use('default')
sns.set_style("whitegrid")

# Create the scatter plot
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Color palette for different target values - high contrast colors
colors = ['#FF0000', '#0000FF', '#00AA00', '#FF8C00', '#8B00FF', '#000000']
target_values = sorted(df['target'].unique())

# Main scatter plot: CP (X) vs ST Slope (Y), colored by Target
ax1 = axes[0]

for i, target_val in enumerate(target_values):
    data_subset = df[df['target'] == target_val]
    
    # Add larger jitter to spread points out more
    x_jitter = data_subset[cp_col] + np.random.normal(0, 0.15, len(data_subset))
    y_jitter = data_subset[oldpeak_col] + np.random.normal(0, 0.15, len(data_subset))
    
    ax1.scatter(x_jitter, y_jitter, 
               alpha=0.8, s=80, 
               color=colors[i % len(colors)], 
               label=f'Target {target_val}',
               edgecolors='white', linewidth=1.2)

ax1.set_xlabel('Chest Pain Type (CP)', fontweight='bold', fontsize=14)
ax1.set_ylabel('Oldpeak', fontweight='bold', fontsize=14)
ax1.set_title('Scatter Plot: Chest Pain Type vs ST Slope\n(Colored by Target)', 
              fontweight='bold', fontsize=16)
ax1.grid(True, alpha=0.3)
ax1.legend(title='Target', title_fontsize=12, fontsize=11)

# Set axis ticks to show the actual values
ax1.set_xticks(sorted(df[cp_col].unique()))
ax1.set_yticks(sorted(df[oldpeak_col].unique()))

# Second plot: Same data but with larger points and no jitter for clarity
ax2 = axes[1]

for i, target_val in enumerate(target_values):
    data_subset = df[df['target'] == target_val]
    
    ax2.scatter(data_subset[cp_col], data_subset[oldpeak_col], 
               alpha=0.8, s=100, 
               color=colors[i % len(colors)], 
               label=f'Target {target_val}',
               edgecolors='white', linewidth=1.5)

ax2.set_xlabel('Chest Pain Type (CP)', fontweight='bold', fontsize=14)
ax2.set_ylabel('Oldpeak', fontweight='bold', fontsize=14)
ax2.set_title('Scatter Plot: CP vs ST Slope\n(No Jitter)', 
              fontweight='bold', fontsize=16)
ax2.grid(True, alpha=0.3)

# Set axis ticks
ax2.set_xticks(sorted(df[cp_col].unique()))
ax2.set_yticks(sorted(df[oldpeak_col].unique()))

plt.tight_layout()

# Save the plot
output_file = 'cp_oldpeak_scatter.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"\nScatter plot saved as: {output_file}")

plt.show()

# Create a summary table
print("\n" + "="*60)
print("SUMMARY: CP vs Oldpeak by TARGET")
print("="*60)

# Cross-tabulation showing count of each combination
crosstab_count = pd.crosstab([df[cp_col], df[oldpeak_col]], df['target'], margins=True)
print("\nCount of each combination:")
print(crosstab_count)

# Percentage distribution
crosstab_pct = pd.crosstab([df[cp_col], df[oldpeak_col]], df['target'], normalize='index') * 100
print("\nPercentage distribution by CP and ST Slope:")
print(crosstab_pct.round(1))

# Show mean target value for each CP and ST Slope combination
mean_target = df.groupby([cp_col, oldpeak_col])['target'].agg(['count', 'mean']).round(3)
print("\nMean target value for each combination:")
print(mean_target)

print("\nScript completed successfully!")
