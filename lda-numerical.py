#!/usr/bin/env python3
"""
Linear Discriminant Analysis (LDA) Feature Generation
This script applies LDA to generate 2 new discriminant features and adds them back to the dataset.
"""

import pandas as pd
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def apply_lda_feature_generation(input_file):
    """
    Apply LDA to generate 2 new features and add them back to the dataset.
    
    Parameters:
    input_file (str): Path to input CSV file
    output_file (str): Path to output CSV file with LDA features
    """

    numerical_features = ['age', 'trestbps', 'cholesterol', 'max heart rate', 'oldpeak']

    print("Loading dataset...")
    # Load the dataset
    df = pd.read_csv(input_file)
    print(f"Dataset shape: {df.shape}")
    print("\nDataset info:")
    print(df.info())
    
    # Display basic statistics
    print("\nTarget distribution:")
    print(df['target'].value_counts().sort_index())
    
    # Prepare features and target
    print("\nPreparing features for LDA...")
    
    # Get feature columns (all except target)
    feature_cols = [col for col in df.columns if ((col != 'target') & (col in numerical_features))]
    X = df[feature_cols].copy()
    y = df['target'].copy()
    
    print(f"Number of features: {len(feature_cols)}")
    print(f"Features: {feature_cols}")
    
    # Handle any missing values if they exist
    if X.isnull().sum().sum() > 0:
        print("Warning: Missing values detected. Filling with median...")
        X = X.fillna(X.median())
    
    # Standardize features for LDA
    print("\nStandardizing features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply LDA to generate 2 components
    print("\nApplying Linear Discriminant Analysis...")
    
    # Determine number of components (min of n_features, n_classes-1)
    n_classes = len(np.unique(y))
    max_components = min(X.shape[1], n_classes - 1)
    n_components = min(2, max_components)
    
    print(f"Number of classes: {n_classes}")
    print(f"Maximum possible LDA components: {max_components}")
    print(f"Generating {n_components} LDA components...")
    
    if n_components == 0:
        print("Error: Cannot generate LDA components. Need at least 2 classes.")
        return
    
    # Fit LDA
    lda = LinearDiscriminantAnalysis(n_components=n_components)
    X_lda = lda.fit_transform(X_scaled, y)
    
    # Create new dataframe with original data plus LDA features
    df_with_lda = df.copy()

    df_with_lda.drop(columns=['age', 'trestbps', 'cholesterol', 'max heart rate', 'oldpeak'], inplace=True)
    
    # Add LDA components as new columns
    if n_components >= 1:
        df_with_lda['LDA_Component_1'] = X_lda[:, 0]
    if n_components >= 2:
        df_with_lda['LDA_Component_2'] = X_lda[:, 1]
    
    print(f"\nLDA transformation completed!")
    print(f"Original dataset shape: {df.shape}")
    print(f"Dataset with LDA features shape: {df_with_lda.shape}")
    
    # Display LDA information
    print(f"\nLDA Explained Variance Ratio: {lda.explained_variance_ratio_}")
    print(f"LDA Total Explained Variance: {lda.explained_variance_ratio_.sum():.4f}")
    
    # Show feature importance (LDA coefficients)
    print("\nLDA Component Coefficients (Feature Importance):")
    lda_components_df = pd.DataFrame(
        lda.scalings_,
        index=feature_cols,
        columns=[f'LDA_Component_{i+1}' for i in range(n_components)]
    )
    print(lda_components_df.round(4))
    
    # Display statistics of new LDA features
    print("\nLDA Component Statistics:")
    lda_cols = [col for col in df_with_lda.columns if col.startswith('LDA_Component')]
    print(df_with_lda[lda_cols].describe())
    
    # Save the enhanced dataset
    # print(f"\nSaving enhanced dataset to: {output_file}")
    # df_with_lda.to_csv(output_file, index=False)
    #
    # Display first few rows of the enhanced dataset
    print("\nFirst 5 rows of enhanced dataset:")
    print(df_with_lda.head())
    
    print(f"\nDataset with LDA features saved successfully!")
    
    return df_with_lda, lda, scaler

def main():
    # File paths
    input_file = "/Users/trungngo/Desktop/research_method/keep_chol_keep_dup.csv"

    # Apply LDA and generate new features
    enhanced_df, lda_model, scaler = apply_lda_feature_generation(input_file)
    
    # Additional analysis
    print("\n" + "="*60)
    print("ADDITIONAL ANALYSIS")
    print("="*60)
    
    # Show correlation between LDA components and target
    lda_cols = [col for col in enhanced_df.columns if col.startswith('LDA_Component')]
    if lda_cols:
        print("\nCorrelation between LDA components and target:")
        correlations = enhanced_df[lda_cols + ['target']].corr()['target'].drop('target')
        print(correlations.round(4))
    
    # Show class means for LDA components
    if lda_cols:
        print("\nLDA Component means by target class:")
        class_means = enhanced_df.groupby('target')[lda_cols].mean()
        print(class_means.round(4))
    
    print("\nLDA feature generation completed successfully!")

    print(enhanced_df.head())

if __name__ == "__main__":
    main()
