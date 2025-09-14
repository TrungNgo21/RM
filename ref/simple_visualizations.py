#!/usr/bin/env python3

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def create_visualizations():
    # Load data
    df = pd.read_csv('Heart_Attack.csv')
    
    # Keep original target values: 0 = No heart disease, 1 = Mild heart disease, 2 = Severe heart disease
    # df['target'] = (df['target'] > 0).astype(int)  # Comment out binary conversion
    
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # 1. Target distribution
    plt.figure(figsize=(8, 6))
    target_counts = df['target'].value_counts().sort_index()
    labels = ['No Heart Disease', 'Mild Heart Disease', 'Severe Heart Disease']
    colors = ['lightblue', 'lightcoral', 'darkred']
    plt.pie(target_counts.values, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
    plt.title('Heart Disease Distribution', fontsize=14, fontweight='bold')
    plt.savefig('target_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. Age distribution by target
    plt.figure(figsize=(10, 6))
    target_values = sorted(df['target'].unique())
    colors_map = {0: 'lightblue', 1: 'lightcoral', 2: 'darkred'}
    labels_map = {0: 'No Heart Disease', 1: 'Mild Heart Disease', 2: 'Severe Heart Disease'}
    
    for target in target_values:
        subset = df[df['target'] == target]
        plt.hist(subset['age'], bins=15, alpha=0.7, 
                label=labels_map.get(target, f'Target {target}'),
                color=colors_map.get(target, 'gray'))
    plt.title('Age Distribution by Heart Disease Status', fontsize=14, fontweight='bold')
    plt.xlabel('Age')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('age_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 3. Correlation heatmap
    plt.figure(figsize=(12, 10))
    corr_matrix = df.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdBu_r', center=0,
                square=True, fmt='.2f', cbar_kws={"shrink": .8})
    plt.title('Correlation Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 4. Box plots for key variables
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Age
    df['target_label'] = df['target'].map({0: 'No Heart Disease', 1: 'Mild Heart Disease', 2: 'Severe Heart Disease'})
    sns.boxplot(data=df, x='target_label', y='age', ax=axes[0,0], palette=['lightblue', 'lightcoral', 'darkred'])
    axes[0,0].set_title('Age by Heart Disease Status')
    
    # Max Heart Rate
    sns.boxplot(data=df, x='target_label', y='max heart rate', ax=axes[0,1], palette=['lightblue', 'lightcoral', 'darkred'])
    axes[0,1].set_title('Max Heart Rate by Heart Disease Status')
    
    # Cholesterol
    sns.boxplot(data=df, x='target_label', y='cholesterol', ax=axes[1,0], palette=['lightblue', 'lightcoral', 'darkred'])
    axes[1,0].set_title('Cholesterol by Heart Disease Status')
    
    # Resting BP
    sns.boxplot(data=df, x='target_label', y='trestbps', ax=axes[1,1], palette=['lightblue', 'lightcoral', 'darkred'])
    axes[1,1].set_title('Resting Blood Pressure by Heart Disease Status')
    
    plt.tight_layout()
    plt.savefig('boxplots_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 5. Categorical variables analysis
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Gender
    gender_target = pd.crosstab(df['sex'], df['target_label'])
    gender_target.plot(kind='bar', ax=axes[0,0], color=['lightblue', 'lightcoral', 'darkred'])
    axes[0,0].set_title('Heart Disease by Gender')
    axes[0,0].set_xlabel('Gender (0=Female, 1=Male)')
    axes[0,0].set_xticklabels(['Female', 'Male'], rotation=0)
    axes[0,0].legend()
    
    # Chest Pain Type
    cp_target = pd.crosstab(df['Chest pain type'], df['target_label'])
    cp_target.plot(kind='bar', ax=axes[0,1], color=['lightblue', 'lightcoral', 'darkred'])
    axes[0,1].set_title('Heart Disease by Chest Pain Type')
    axes[0,1].set_xlabel('Chest Pain Type')
    axes[0,1].legend()
    
    # Exercise Angina
    exang_target = pd.crosstab(df['exercise angina'], df['target_label'])
    exang_target.plot(kind='bar', ax=axes[1,0], color=['lightblue', 'lightcoral', 'darkred'])
    axes[1,0].set_title('Heart Disease by Exercise Angina')
    axes[1,0].set_xlabel('Exercise Angina (0=No, 1=Yes)')
    axes[1,0].set_xticklabels(['No', 'Yes'], rotation=0)
    axes[1,0].legend()
    
    # Fasting Blood Sugar
    fbs_target = pd.crosstab(df['fasting blood sugar'], df['target_label'])
    fbs_target.plot(kind='bar', ax=axes[1,1], color=['lightblue', 'lightcoral', 'darkred'])
    axes[1,1].set_title('Heart Disease by Fasting Blood Sugar')
    axes[1,1].set_xlabel('Fasting Blood Sugar (0=≤120, 1=>120)')
    axes[1,1].set_xticklabels(['≤120 mg/dl', '>120 mg/dl'], rotation=0)
    axes[1,1].legend()
    
    plt.tight_layout()
    plt.savefig('categorical_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("All visualizations created successfully!")
    print("Generated files:")
    print("- target_distribution.png")
    print("- age_distribution.png")
    print("- correlation_matrix.png")
    print("- boxplots_comparison.png")
    print("- categorical_analysis.png")

if __name__ == "__main__":
    create_visualizations()
