import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.gridspec import GridSpec

# Load the data
df = pd.read_csv('Heart_Attack.csv')

# Set up the plotting style
plt.style.use('default')
sns.set_palette("husl")

# Get all columns except target
feature_columns = [col for col in df.columns if col != 'target']
n_features = len(feature_columns)

# Calculate grid dimensions for subplots
n_cols = 4
n_rows = (n_features + n_cols - 1) // n_cols

# Create figure with subplots
fig = plt.figure(figsize=(20, 5 * n_rows))
gs = GridSpec(n_rows, n_cols, figure=fig, hspace=0.3, wspace=0.3)

# Define colors for different target values
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
target_values = sorted(df['target'].unique())

print("Creating scatter plots for all variables vs target...")
print(f"Dataset shape: {df.shape}")
print(f"Target distribution:\n{df['target'].value_counts().sort_index()}")
print(f"\nFeatures: {feature_columns}")

for idx, feature in enumerate(feature_columns):
    row = idx // n_cols
    col = idx % n_cols
    ax = fig.add_subplot(gs[row, col])
    
    # Create scatter plot for each target value
    for i, target_val in enumerate(target_values):
        mask = df['target'] == target_val
        ax.scatter(df[mask][feature], df[mask]['target'], 
                  alpha=0.6, s=30, color=colors[i % len(colors)], 
                  label=f'Target {target_val}', edgecolors='white', linewidth=0.5)
    
    # Add jitter to y-axis for better visualization
    y_jitter = np.random.normal(0, 0.05, len(df))
    for i, target_val in enumerate(target_values):
        mask = df['target'] == target_val
        y_values = df[mask]['target'] + y_jitter[mask]
        ax.scatter(df[mask][feature], y_values, 
                  alpha=0.4, s=15, color=colors[i % len(colors)])
    
    ax.set_xlabel(feature, fontsize=10, fontweight='bold')
    ax.set_ylabel('Target', fontsize=10, fontweight='bold')
    ax.set_title(f'{feature} vs Target', fontsize=11, fontweight='bold', pad=10)
    ax.grid(True, alpha=0.3)
    
    # Set y-axis to show target values
    ax.set_yticks(target_values)
    ax.set_ylim(min(target_values) - 0.5, max(target_values) + 0.5)
    
    # Add legend only to first subplot
    if idx == 0:
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)

# Remove empty subplots
for idx in range(n_features, n_rows * n_cols):
    row = idx // n_cols
    col = idx % n_cols
    fig.add_subplot(gs[row, col]).remove()

plt.suptitle('Scatter Plots: All Variables vs Target Variable', 
             fontsize=16, fontweight='bold', y=0.98)

# Save the plot
plt.savefig('scatter_plots_all_variables.png', dpi=300, bbox_inches='tight')
plt.show()

# Create a correlation heatmap for additional insights
plt.figure(figsize=(14, 10))
correlation_matrix = df.corr()
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))

# Create heatmap
sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='RdYlBu_r', 
            center=0, square=True, linewidths=0.5, cbar_kws={"shrink": .8},
            fmt='.2f')

plt.title('Correlation Matrix: All Variables', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

# Create a more detailed analysis for continuous variables
continuous_vars = ['age', 'trestbps', 'cholesterol', 'max heart rate', 'oldpeak']

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

for idx, var in enumerate(continuous_vars):
    if var in df.columns:
        ax = axes[idx]
        
        # Create violin plot
        df_melted = df[[var, 'target']].copy()
        df_melted['target'] = df_melted['target'].astype(str)
        
        sns.violinplot(data=df_melted, x='target', y=var, ax=ax, palette='Set2')
        
        # Add scatter points
        for i, target_val in enumerate(target_values):
            mask = df['target'] == target_val
            x_pos = [i] * sum(mask)
            y_pos = df[mask][var]
            ax.scatter(x_pos, y_pos, alpha=0.3, s=10, color='black')
        
        ax.set_title(f'{var} Distribution by Target', fontsize=12, fontweight='bold')
        ax.set_xlabel('Target', fontsize=10, fontweight='bold')
        ax.set_ylabel(var, fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)

# Remove empty subplot
if len(continuous_vars) < len(axes):
    axes[-1].remove()

plt.suptitle('Distribution Analysis: Continuous Variables by Target', 
             fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig('continuous_variables_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# Print summary statistics
print("\n" + "="*60)
print("SUMMARY STATISTICS BY TARGET")
print("="*60)

for target_val in target_values:
    print(f"\nTarget {target_val}:")
    subset = df[df['target'] == target_val]
    print(f"Count: {len(subset)}")
    print(f"Percentage: {len(subset)/len(df)*100:.1f}%")
    
    # Show means for continuous variables
    for var in continuous_vars:
        if var in df.columns:
            mean_val = subset[var].mean()
            print(f"  {var}: {mean_val:.2f}")

print(f"\nTotal dataset size: {len(df)} samples")
print(f"Number of features: {len(feature_columns)}")
