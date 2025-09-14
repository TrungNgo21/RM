#!/usr/bin/env python3

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Load the dataset
df = pd.read_csv('Heart_Attack.csv')

print("Dataset loaded successfully!")
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# Check for cholesterol = 0 and blood pressure = 0
chol_zero = df[df['cholesterol'] == 0]
bp_zero = df[df['trestbps'] == 0]

print(f"\nNumber of records with cholesterol = 0: {len(chol_zero)}")
print(f"Number of records with trestbps = 0: {len(bp_zero)}")

# Display some statistics
print(f"\nCholesterol statistics:")
print(f"Min: {df['cholesterol'].min()}")
print(f"Max: {df['cholesterol'].max()}")
print(f"Mean: {df['cholesterol'].mean():.2f}")

print(f"\nResting Blood Pressure (trestbps) statistics:")
print(f"Min: {df['trestbps'].min()}")
print(f"Max: {df['trestbps'].max()}")
print(f"Mean: {df['trestbps'].mean():.2f}")

# Set up the plotting style
plt.style.use('default')
sns.set_palette("husl")

# Create the three requested plots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Plot 1: Scatter plot between cholesterol = 0 and target
ax1 = axes[0, 0]
if len(chol_zero) > 0:
    # Create a scatter plot with some jitter for better visualization
    x_jitter = np.random.normal(0, 0.02, len(chol_zero))
    y_jitter = np.random.normal(0, 0.02, len(chol_zero))
    
    scatter1 = ax1.scatter(chol_zero['cholesterol'] + x_jitter, 
                          chol_zero['target'] + y_jitter,
                          c=chol_zero['target'], 
                          cmap='viridis', 
                          alpha=0.7,
                          s=60)
    ax1.set_xlabel('Cholesterol (= 0)')
    ax1.set_ylabel('Target (Heart Disease)')
    ax1.set_title(f'Scatter Plot: Cholesterol = 0 vs Target\n(n = {len(chol_zero)} patients)')
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(['No Heart Disease', 'Heart Disease'])
    ax1.grid(True, alpha=0.3)
    
    # Add colorbar
    cbar1 = plt.colorbar(scatter1, ax=ax1)
    cbar1.set_label('Heart Disease')
else:
    ax1.text(0.5, 0.5, 'No records with cholesterol = 0', 
             ha='center', va='center', transform=ax1.transAxes)
    ax1.set_title('Scatter Plot: Cholesterol = 0 vs Target\n(No data available)')

# Plot 2: Scatter plot between resting blood pressure = 0 and target
ax2 = axes[0, 1]
if len(bp_zero) > 0:
    # Create a scatter plot with some jitter for better visualization
    x_jitter = np.random.normal(0, 0.02, len(bp_zero))
    y_jitter = np.random.normal(0, 0.02, len(bp_zero))
    
    scatter2 = ax2.scatter(bp_zero['trestbps'] + x_jitter, 
                          bp_zero['target'] + y_jitter,
                          c=bp_zero['target'], 
                          cmap='viridis', 
                          alpha=0.7,
                          s=60)
    ax2.set_xlabel('Resting Blood Pressure (= 0)')
    ax2.set_ylabel('Target (Heart Disease)')
    ax2.set_title(f'Scatter Plot: Blood Pressure = 0 vs Target\n(n = {len(bp_zero)} patients)')
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(['No Heart Disease', 'Heart Disease'])
    ax2.grid(True, alpha=0.3)
    
    # Add colorbar
    cbar2 = plt.colorbar(scatter2, ax=ax2)
    cbar2.set_label('Heart Disease')
else:
    ax2.text(0.5, 0.5, 'No records with blood pressure = 0', 
             ha='center', va='center', transform=ax2.transAxes)
    ax2.set_title('Scatter Plot: Blood Pressure = 0 vs Target\n(No data available)')

# Plot 3: Scatter plot with cholesterol = 0 as y-axis, blood pressure = 0 as x-axis, target as labels
ax3 = axes[1, 0]

# Find records that have either cholesterol = 0 OR blood pressure = 0
combined_data = df[(df['cholesterol'] == 0) | (df['trestbps'] == 0)]

if len(combined_data) > 0:
    # For this plot, we'll show the actual values but focus on the zero cases
    chol_for_plot = combined_data['cholesterol'].copy()
    bp_for_plot = combined_data['trestbps'].copy()
    
    # Add some jitter to make points visible when they overlap
    x_jitter = np.random.normal(0, 0.5, len(combined_data))
    y_jitter = np.random.normal(0, 2, len(combined_data))
    
    scatter3 = ax3.scatter(bp_for_plot + x_jitter, 
                          chol_for_plot + y_jitter,
                          c=combined_data['target'], 
                          cmap='viridis', 
                          alpha=0.7,
                          s=60)
    ax3.set_xlabel('Resting Blood Pressure')
    ax3.set_ylabel('Cholesterol')
    ax3.set_title(f'Scatter Plot: Cholesterol vs Blood Pressure\n(Records with either = 0, n = {len(combined_data)})')
    ax3.grid(True, alpha=0.3)
    
    # Add colorbar
    cbar3 = plt.colorbar(scatter3, ax=ax3)
    cbar3.set_label('Heart Disease')
    cbar3.set_ticks([0, 1])
    cbar3.set_ticklabels(['No', 'Yes'])
else:
    ax3.text(0.5, 0.5, 'No records with cholesterol = 0 or blood pressure = 0', 
             ha='center', va='center', transform=ax3.transAxes)
    ax3.set_title('Scatter Plot: Cholesterol vs Blood Pressure\n(No relevant data available)')

# Plot 4: Alternative view - show distribution of zero values
ax4 = axes[1, 1]

# Create a summary plot showing the distribution of zero values
zero_counts = {
    'Cholesterol = 0': len(chol_zero),
    'Blood Pressure = 0': len(bp_zero),
    'Both = 0': len(df[(df['cholesterol'] == 0) & (df['trestbps'] == 0)]),
    'Either = 0': len(df[(df['cholesterol'] == 0) | (df['trestbps'] == 0)])
}

bars = ax4.bar(zero_counts.keys(), zero_counts.values(), color=['skyblue', 'lightcoral', 'lightgreen', 'gold'])
ax4.set_ylabel('Number of Patients')
ax4.set_title('Distribution of Zero Values in Dataset')
ax4.tick_params(axis='x', rotation=45)

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height + 0.5,
             f'{int(height)}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('cholesterol_bp_zero_scatter_plots.png', dpi=300, bbox_inches='tight')
print(f"\n✓ Scatter plots saved as 'cholesterol_bp_zero_scatter_plots.png'")

# Additional analysis: Show some sample records with zero values
print(f"\nSample records with cholesterol = 0:")
if len(chol_zero) > 0:
    print(chol_zero[['age', 'sex', 'cholesterol', 'trestbps', 'target']].head())
else:
    print("No records found")

print(f"\nSample records with blood pressure = 0:")
if len(bp_zero) > 0:
    print(bp_zero[['age', 'sex', 'cholesterol', 'trestbps', 'target']].head())
else:
    print("No records found")

plt.show()

