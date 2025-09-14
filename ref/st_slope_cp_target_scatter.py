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

# Check the column names for ST slope and Chest pain type
print("\nColumn names containing 'ST' or 'slope':")
st_cols = [col for col in df.columns if 'ST' in col or 'slope' in col.lower()]
print(st_cols)

print("\nColumn names containing 'chest' or 'pain':")
cp_cols = [col for col in df.columns if 'chest' in col.lower() or 'pain' in col.lower()]
print(cp_cols)

# Use the correct column names
st_slope_col = 'ST slope'
cp_col = 'Chest pain type'

print(f"\nUsing columns:")
print(f"ST Slope: {st_slope_col}")
print(f"Chest Pain: {cp_col}")
print(f"Target: target")

# Check unique values
print(f"\n{st_slope_col} unique values: {sorted(df[st_slope_col].unique())}")
print(f"{cp_col} unique values: {sorted(df[cp_col].unique())}")
print(f"Target unique values: {sorted(df['target'].unique())}")

# Set style
plt.style.use('default')
sns.set_style("whitegrid")

# Create a figure with multiple scatter plot visualizations
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# Color palette
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
target_values = sorted(df['target'].unique())

# 1. ST Slope vs Target
ax1 = axes[0, 0]
for i, target_val in enumerate(target_values):
    data_subset = df[df['target'] == target_val]
    y_jitter = np.random.normal(target_val, 0.05, len(data_subset))
    
    ax1.scatter(data_subset[st_slope_col], y_jitter, 
               alpha=0.6, s=50, 
               color=colors[i % len(colors)], 
               label=f'Target {target_val}',
               edgecolors='white', linewidth=0.5)

ax1.set_xlabel('ST Slope', fontweight='bold', fontsize=12)
ax1.set_ylabel('Target', fontweight='bold', fontsize=12)
ax1.set_title('ST Slope vs Target', fontweight='bold', fontsize=14)
ax1.grid(True, alpha=0.3)
ax1.set_ylim(min(target_values) - 0.3, max(target_values) + 0.3)
ax1.set_yticks(target_values)
ax1.legend()

# 2. Chest Pain Type vs Target
ax2 = axes[0, 1]
for i, target_val in enumerate(target_values):
    data_subset = df[df['target'] == target_val]
    y_jitter = np.random.normal(target_val, 0.05, len(data_subset))
    
    ax2.scatter(data_subset[cp_col], y_jitter, 
               alpha=0.6, s=50, 
               color=colors[i % len(colors)], 
               label=f'Target {target_val}',
               edgecolors='white', linewidth=0.5)

ax2.set_xlabel('Chest Pain Type', fontweight='bold', fontsize=12)
ax2.set_ylabel('Target', fontweight='bold', fontsize=12)
ax2.set_title('Chest Pain Type vs Target', fontweight='bold', fontsize=14)
ax2.grid(True, alpha=0.3)
ax2.set_ylim(min(target_values) - 0.3, max(target_values) + 0.3)
ax2.set_yticks(target_values)

# 3. ST Slope vs Chest Pain Type (colored by Target)
ax3 = axes[0, 2]
for i, target_val in enumerate(target_values):
    data_subset = df[df['target'] == target_val]
    
    ax3.scatter(data_subset[st_slope_col], data_subset[cp_col], 
               alpha=0.7, s=50, 
               color=colors[i % len(colors)], 
               label=f'Target {target_val}',
               edgecolors='white', linewidth=0.5)

ax3.set_xlabel('ST Slope', fontweight='bold', fontsize=12)
ax3.set_ylabel('Chest Pain Type', fontweight='bold', fontsize=12)
ax3.set_title('ST Slope vs Chest Pain Type\n(colored by Target)', fontweight='bold', fontsize=14)
ax3.grid(True, alpha=0.3)

# 4. Box plot: ST Slope by Target
ax4 = axes[1, 0]
df_temp = df.copy()
df_temp['target_str'] = df_temp['target'].astype(str)
sns.boxplot(data=df_temp, x='target_str', y=st_slope_col, ax=ax4, palette='Set2')
ax4.set_xlabel('Target', fontweight='bold', fontsize=12)
ax4.set_ylabel('ST Slope', fontweight='bold', fontsize=12)
ax4.set_title('ST Slope Distribution by Target', fontweight='bold', fontsize=14)

# 5. Box plot: Chest Pain Type by Target
ax5 = axes[1, 1]
sns.boxplot(data=df_temp, x='target_str', y=cp_col, ax=ax5, palette='Set2')
ax5.set_xlabel('Target', fontweight='bold', fontsize=12)
ax5.set_ylabel('Chest Pain Type', fontweight='bold', fontsize=12)
ax5.set_title('Chest Pain Type Distribution by Target', fontweight='bold', fontsize=14)

# 6. Heatmap: Cross-tabulation
ax6 = axes[1, 2]
# Create a pivot table for heatmap
pivot_data = pd.crosstab(df[st_slope_col], df[cp_col], df['target'], aggfunc='mean')
sns.heatmap(pivot_data, annot=True, cmap='RdYlBu_r', ax=ax6, fmt='.2f')
ax6.set_xlabel('Chest Pain Type', fontweight='bold', fontsize=12)
ax6.set_ylabel('ST Slope', fontweight='bold', fontsize=12)
ax6.set_title('Average Target by ST Slope & CP', fontweight='bold', fontsize=14)

plt.suptitle('Scatter Plot Analysis: ST Slope, Chest Pain Type, and Target', 
             fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout()

# Save the plot
output_file = 'st_slope_cp_target_scatter.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"\nScatter plots saved as: {output_file}")

plt.show()

# Print detailed statistics
print("\n" + "="*60)
print("DETAILED ANALYSIS: ST SLOPE, CHEST PAIN TYPE, AND TARGET")
print("="*60)

print(f"\n1. ST SLOPE ANALYSIS:")
st_slope_stats = df.groupby('target')[st_slope_col].agg(['count', 'mean', 'std']).round(3)
print(st_slope_stats)

print(f"\n2. CHEST PAIN TYPE ANALYSIS:")
cp_stats = df.groupby('target')[cp_col].agg(['count', 'mean', 'std']).round(3)
print(cp_stats)

print(f"\n3. CROSS-TABULATION: ST SLOPE vs TARGET")
st_target_crosstab = pd.crosstab(df[st_slope_col], df['target'], margins=True)
print(st_target_crosstab)

print(f"\n4. CROSS-TABULATION: CHEST PAIN TYPE vs TARGET")
cp_target_crosstab = pd.crosstab(df[cp_col], df['target'], margins=True)
print(cp_target_crosstab)

print(f"\n5. CORRELATION ANALYSIS:")
correlations = df[[st_slope_col, cp_col, 'target']].corr()
print(correlations)

print("\nScript completed successfully!")
