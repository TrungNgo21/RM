#!/usr/bin/env python3

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, ttest_ind
import warnings
warnings.filterwarnings('ignore')

def main():
    # Load the dataset
    df = pd.read_csv('Heart_Attack.csv')
    
    print("="*60)
    print("HEART ATTACK DATA ANALYSIS SUMMARY")
    print("="*60)
    
    # Basic dataset info
    print(f"\nDataset shape: {df.shape}")
    print(f"Features: {list(df.columns)}")
    
    # Check for missing values
    missing = df.isnull().sum()
    print(f"\nMissing values: {missing.sum()} total")
    
    # Basic statistics
    print("\nBasic Statistics:")
    print(df.describe())
    
    # Target variable distribution
    print(f"\nTarget Variable Distribution:")
    target_dist = df['target'].value_counts()
    print(f"No Heart Disease (0): {target_dist[0]} ({target_dist[0]/len(df)*100:.1f}%)")
    print(f"Heart Disease (1): {target_dist[1]} ({target_dist[1]/len(df)*100:.1f}%)")
    
    # Correlation with target
    print(f"\nCorrelations with Target Variable:")
    numerical_cols = ['age', 'trestbps', 'cholesterol', 'max heart rate', 'oldpeak']
    for col in numerical_cols:
        corr = df[col].corr(df['target'])
        print(f"{col}: {corr:.3f}")
    
    # Age analysis
    print(f"\nAge Analysis:")
    print(f"Age range: {df['age'].min()}-{df['age'].max()}")
    print(f"Mean age: {df['age'].mean():.1f}")
    print(f"Mean age with heart disease: {df[df['target']==1]['age'].mean():.1f}")
    print(f"Mean age without heart disease: {df[df['target']==0]['age'].mean():.1f}")
    
    # Gender analysis
    print(f"\nGender Analysis:")
    gender_target = pd.crosstab(df['sex'], df['target'])
    print("Gender vs Heart Disease:")
    print(gender_target)
    
    # Chest pain analysis
    print(f"\nChest Pain Type Analysis:")
    cp_target = pd.crosstab(df['Chest pain type'], df['target'])
    print("Chest Pain Type vs Heart Disease:")
    print(cp_target)
    
    # Statistical tests
    print(f"\nStatistical Tests (T-tests for numerical variables):")
    for col in numerical_cols:
        group_0 = df[df['target'] == 0][col]
        group_1 = df[df['target'] == 1][col]
        t_stat, p_value = ttest_ind(group_0, group_1)
        significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""
        print(f"{col}: p-value = {p_value:.6f} {significance}")
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)

if __name__ == "__main__":
    main()
