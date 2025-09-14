#!/usr/bin/env python3

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load the data
print("Loading Heart Attack dataset...")
df = pd.read_csv('Heart_Attack.csv')

print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"Target distribution:\n{df['target'].value_counts().sort_index()}")

# Set style
plt.style.use('default')
sns.set_style("whitegrid")

# Get feature columns (all except target)
feature_columns = [col for col in df.columns if col != 'target']
n_features = len(feature_columns)

# Create scatter plots in a grid
n_cols = 4
n_rows = (n_features + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5 * n_rows))
if n_rows == 1:
    axes = axes.reshape(1, -1)

# Color palette for different target values
colors = ['red', 'blue', 'green', 'orange', 'purple']
target_values = sorted(df['target'].unique())

for idx, feature in enumerate(feature_columns):
    row = idx // n_cols
    col = idx % n_cols
    ax = axes[row, col]
    
    # Create scatter plot
    for i, target_val in enumerate(target_values):
        data_subset = df[df['target'] == target_val]
        
        # Add some jitter to y-axis for categorical target
        y_jitter = np.random.normal(target_val, 0.05, len(data_subset))
        
        ax.scatter(data_subset[feature], y_jitter, 
                  alpha=0.6, s=30, 
                  color=colors[i % len(colors)], 
                  label=f'Target {target_val}',
                  edgecolors='white', linewidth=0.5)
    
    ax.set_xlabel(feature, fontweight='bold')
    ax.set_ylabel('Target', fontweight='bold')
    ax.set_title(f'{feature} vs Target', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Set y-axis limits and ticks
    ax.set_ylim(min(target_values) - 0.3, max(target_values) + 0.3)
    ax.set_yticks(target_values)
    
    # Add legend only to first subplot
    if idx == 0:
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

# Remove empty subplots
for idx in range(n_features, n_rows * n_cols):
    row = idx // n_cols
    col = idx % n_cols
    fig.delaxes(axes[row, col])

plt.suptitle('Scatter Plots: All Variables vs Target Variable', 
             fontsize=16, fontweight='bold')
plt.tight_layout()

# Save the plot
output_file = 'scatter_plots_all_variables.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"Scatter plots saved as: {output_file}")

plt.show()

# Create a simple correlation analysis
print("\n" + "="*50)
print("CORRELATION WITH TARGET VARIABLE")
print("="*50)

correlations = df.corr()['target'].drop('target').sort_values(key=abs, ascending=False)
for feature, corr in correlations.items():
    print(f"{feature:20s}: {corr:6.3f}")

print("\nScript completed successfully!")
