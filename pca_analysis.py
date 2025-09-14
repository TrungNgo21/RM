import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv('catboost/Heart_Attack_ADASYN_upsampled-base.csv')

print("Original dataset shape:", df.shape)
print("\nFirst few rows:")
print(df.head())

print("\nDataset info:")
print(df.info())

# Separate features and target
# Assuming 'target' is the last column based on the header
feature_columns = df.columns[:-1]  # All columns except the last one (target)
X = df[feature_columns]
y = df['target']

print(f"\nFeatures selected for PCA: {list(feature_columns)}")
print(f"Feature matrix shape: {X.shape}")

# Check for missing values
print(f"\nMissing values in features:")
print(X.isnull().sum())

# Handle any missing values if they exist
if X.isnull().sum().sum() > 0:
    print("Filling missing values with median...")
    X = X.fillna(X.median())

# Standardize the features (important for PCA)
print("\nStandardizing features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA to extract 2 principal components
print("\nApplying PCA with 2 components...")
pca = PCA(n_components=2)
principal_components = pca.fit_transform(X_scaled)

# Get the explained variance ratio
explained_variance = pca.explained_variance_ratio_
print(f"\nExplained variance ratio:")
print(f"PC1: {explained_variance[0]:.4f} ({explained_variance[0]*100:.2f}%)")
print(f"PC2: {explained_variance[1]:.4f} ({explained_variance[1]*100:.2f}%)")
print(f"Total explained variance: {sum(explained_variance):.4f} ({sum(explained_variance)*100:.2f}%)")

# Create a new dataframe with original data + PCA components
df_with_pca = df.copy()
df_with_pca['PC1'] = principal_components[:, 0]
df_with_pca['PC2'] = principal_components[:, 1]

print(f"\nNew dataset shape: {df_with_pca.shape}")
print("\nDataset with PCA components:")
print(df_with_pca.head())

# Save the new dataset
output_filename = 'Heart_Attack_with_PCA.csv'
df_with_pca.to_csv(output_filename, index=False)
print(f"\nDataset with PCA components saved as '{output_filename}'")

# Display PCA component loadings (feature importance for each PC)
print("\n" + "="*50)
print("PCA Component Loadings (Feature Contributions):")
print("="*50)

loadings_df = pd.DataFrame(
    pca.components_.T,
    columns=['PC1', 'PC2'],
    index=feature_columns
)

print("\nLoadings for each feature:")
print(loadings_df.round(4))

# Find the most important features for each PC
print(f"\nMost important features for PC1:")
pc1_importance = loadings_df['PC1'].abs().sort_values(ascending=False)
for i, (feature, loading) in enumerate(pc1_importance.head(5).items()):
    print(f"{i+1}. {feature}: {loadings_df.loc[feature, 'PC1']:.4f}")

print(f"\nMost important features for PC2:")
pc2_importance = loadings_df['PC2'].abs().sort_values(ascending=False)
for i, (feature, loading) in enumerate(pc2_importance.head(5).items()):
    print(f"{i+1}. {feature}: {loadings_df.loc[feature, 'PC2']:.4f}")

# Create visualizations
print("\nCreating visualizations...")

# Set up the plotting style
plt.style.use('default')
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('PCA Analysis Results', fontsize=16, fontweight='bold')

# 1. Explained variance plot
axes[0, 0].bar(['PC1', 'PC2'], explained_variance, color=['skyblue', 'lightcoral'])
axes[0, 0].set_title('Explained Variance by Principal Component')
axes[0, 0].set_ylabel('Explained Variance Ratio')
axes[0, 0].set_ylim(0, max(explained_variance) * 1.1)
for i, v in enumerate(explained_variance):
    axes[0, 0].text(i, v + 0.01, f'{v:.3f}\n({v*100:.1f}%)', 
                   ha='center', va='bottom', fontweight='bold')

# 2. PCA scatter plot colored by target
scatter = axes[0, 1].scatter(principal_components[:, 0], principal_components[:, 1], 
                            c=y, cmap='viridis', alpha=0.6, s=50)
axes[0, 1].set_xlabel(f'PC1 ({explained_variance[0]*100:.1f}% variance)')
axes[0, 1].set_ylabel(f'PC2 ({explained_variance[1]*100:.1f}% variance)')
axes[0, 1].set_title('PCA Scatter Plot (colored by target)')
plt.colorbar(scatter, ax=axes[0, 1], label='Target')

# 3. Feature loadings heatmap
sns.heatmap(loadings_df.T, annot=True, cmap='RdBu_r', center=0, 
            fmt='.3f', ax=axes[1, 0], cbar_kws={'label': 'Loading Value'})
axes[1, 0].set_title('PCA Loadings Heatmap')
axes[1, 0].set_xlabel('Features')
axes[1, 0].set_ylabel('Principal Components')

# 4. Cumulative explained variance
cumulative_variance = np.cumsum(explained_variance)
axes[1, 1].plot(range(1, len(cumulative_variance) + 1), cumulative_variance, 
                'bo-', linewidth=2, markersize=8)
axes[1, 1].set_xlabel('Number of Components')
axes[1, 1].set_ylabel('Cumulative Explained Variance')
axes[1, 1].set_title('Cumulative Explained Variance')
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].set_xticks(range(1, len(cumulative_variance) + 1))
for i, v in enumerate(cumulative_variance):
    axes[1, 1].text(i + 1, v + 0.02, f'{v:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('pca_analysis_results.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\nVisualization saved as 'pca_analysis_results.png'")

# Summary statistics
print("\n" + "="*50)
print("SUMMARY")
print("="*50)
print(f"✅ Original dataset: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"✅ New dataset: {df_with_pca.shape[0]} rows, {df_with_pca.shape[1]} columns")
print(f"✅ Added 2 principal components (PC1, PC2)")
print(f"✅ Total explained variance: {sum(explained_variance)*100:.2f}%")
print(f"✅ Dataset saved as: {output_filename}")
print(f"✅ Visualization saved as: pca_analysis_results.png")

# Display first few rows with PCA components
print(f"\nFirst 5 rows of the new dataset:")
print(df_with_pca[['age', 'sex', 'target', 'PC1', 'PC2']].head())
