#!/usr/bin/env python3

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load and explore the dataset
print("Loading Heart Attack dataset...")
df = pd.read_csv('Heart_Attack.csv')

# Basic info
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# Clean column names
df.columns = df.columns.str.replace(' ', '_').str.lower()
print(f"Cleaned columns: {list(df.columns)}")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset info:")
print(df.info())

print("\nBasic statistics:")
print(df.describe())

# Check for missing values
print(f"\nMissing values:\n{df.isnull().sum()}")

# Get numerical columns
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print(f"\nNumerical columns: {numerical_cols}")

print("\nCreating visualizations...")

# 1. HISTOGRAMS
fig, axes = plt.subplots(4, 3, figsize=(15, 20))
axes = axes.flatten()

for i, col in enumerate(numerical_cols):
    if i < len(axes):
        axes[i].hist(df[col], bins=25, alpha=0.7, edgecolor='black')
        axes[i].set_title(f'Distribution of {col}')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Frequency')
        axes[i].grid(True, alpha=0.3)

# Hide extra subplots
for i in range(len(numerical_cols), len(axes)):
    axes[i].axis('off')

plt.suptitle('Histograms of All Numerical Features', fontsize=16, y=0.95)
plt.tight_layout()
plt.savefig('histograms.png', dpi=300, bbox_inches='tight')
print("✓ Histograms saved as 'histograms.png'")
plt.close()

# 2. CORRELATION MATRIX
plt.figure(figsize=(12, 10))
corr_matrix = df[numerical_cols].corr()

# Create heatmap
sns.heatmap(corr_matrix, 
            annot=True, 
            cmap='coolwarm', 
            center=0,
            square=True,
            fmt='.2f',
            cbar_kws={"shrink": .8})

plt.title('Correlation Matrix of Numerical Features', fontsize=14, pad=20)
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Correlation matrix saved as 'correlation_matrix.png'")
plt.close()

# Show strongest correlations with target if it exists
if 'target' in df.columns:
    target_corr = corr_matrix['target'].abs().sort_values(ascending=False)
    print(f"\nStrongest correlations with target:")
    for feature, corr in target_corr.head(8).items():
        print(f"  {feature}: {corr:.3f}")

print("\n✓ All visualizations completed successfully!")
print("Files created:")
print("  - histograms.png: Distribution histograms for all numerical features")
print("  - correlation_matrix.png: Correlation matrix heatmap")
