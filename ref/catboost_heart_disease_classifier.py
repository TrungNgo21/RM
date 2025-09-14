#!/usr/bin/env python3
"""
CatBoost Heart Disease Classification Script

This script implements a CatBoost classifier to predict heart disease based on patient data.
The target variable is converted to binary (0: No Heart Disease, 1: Heart Disease) 
with any weird targets (like 2) converted to 1.

Author: AI Assistant
Date: 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, 
                           roc_curve, accuracy_score, precision_score, recall_score, f1_score)
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data(file_path='Heart_Attack.csv'):
    """Load and preprocess the heart disease dataset."""
    print("Loading Heart Attack dataset...")
    df = pd.read_csv(file_path)
    
    print(f"Dataset shape: {df.shape}")
    print(f"\nOriginal target distribution:")
    print(df['target'].value_counts().sort_index())
    
    # Convert target to binary: 0 = No Heart Disease, 1 = Heart Disease
    # Any value other than 0 becomes 1 (including weird target values like 2)
    df['target_binary'] = (df['target'] != 0).astype(int)
    
    print("\nAfter binary conversion:")
    print(df['target_binary'].value_counts().sort_index())
    
    # Show the conversion mapping
    conversion_summary = pd.crosstab(df['target'], df['target_binary'], margins=True)
    print("\nConversion summary (original -> binary):")
    print(conversion_summary)
    
    # Use the binary target for modeling
    df['target'] = df['target_binary']
    df = df.drop('target_binary', axis=1)
    
    print(f"\nFinal target distribution:")
    target_counts = df['target'].value_counts().sort_index()
    total = len(df)
    print(f"No Heart Disease (0): {target_counts[0]:4d} ({target_counts[0]/total*100:5.1f}%)")
    print(f"Heart Disease (1):    {target_counts[1]:4d} ({target_counts[1]/total*100:5.1f}%)")
    
    return df

def identify_features(df):
    """Identify categorical and numerical features."""
    # Based on the dataset description, these are categorical:
    categorical_features = ['sex', 'Chest pain type', 'fasting blood sugar', 
                           'resting ecg', 'exercise angina', 'ST slope']
    numerical_features = ['age', 'trestbps', 'cholesterol', 'max heart rate', 'oldpeak']
    
    print(f"\nCategorical features: {categorical_features}")
    print(f"Numerical features: {numerical_features}")
    
    # Verify that we have all features
    all_features = categorical_features + numerical_features
    missing_features = set(df.columns) - set(all_features + ['target'])
    if missing_features:
        print(f"\nWarning: These features are not categorized: {missing_features}")
    
    # Check unique values in categorical features
    print(f"\nUnique values in categorical features:")
    for feature in categorical_features:
        unique_vals = sorted(df[feature].unique())
        print(f"{feature}: {unique_vals}")
    
    return categorical_features, numerical_features

def prepare_data(df, categorical_features):
    """Prepare data for CatBoost training."""
    X = df.drop('target', axis=1)
    y = df['target']
    
    print(f"\nFeatures shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTrain set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Get categorical feature indices for CatBoost
    categorical_indices = []
    for feature in categorical_features:
        if feature in X.columns:
            categorical_indices.append(X.columns.get_loc(feature))
    
    print(f"\nCategorical feature indices: {categorical_indices}")
    print(f"Categorical features for CatBoost: {[X.columns[i] for i in categorical_indices]}")
    
    return X_train, X_test, y_train, y_test, categorical_indices

def train_catboost_model(X_train, y_train, X_test, y_test, categorical_indices):
    """Train the CatBoost model."""
    print("\nTraining CatBoost model...")
    
    # Initialize CatBoost classifier
    catboost_model = CatBoostClassifier(
        iterations=1000,
        learning_rate=0.1,
        depth=6,
        l2_leaf_reg=3,
        cat_features=categorical_indices,
        random_seed=42,
        verbose=100,
        eval_metric='AUC',
        od_type='Iter',
        od_wait=50
    )
    
    # Train the model
    catboost_model.fit(
        X_train, y_train,
        eval_set=(X_test, y_test),
        use_best_model=True
    )
    
    print("\nModel training completed!")
    return catboost_model

def evaluate_model(model, X_train, y_train, X_test, y_test):
    """Evaluate the trained model."""
    print("\n" + "="*60)
    print("MODEL EVALUATION RESULTS")
    print("="*60)
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_train_pred = model.predict(X_train)
    y_train_pred_proba = model.predict_proba(X_train)[:, 1]
    
    # Calculate metrics for test set
    test_accuracy = accuracy_score(y_test, y_pred)
    test_precision = precision_score(y_test, y_pred)
    test_recall = recall_score(y_test, y_pred)
    test_f1 = f1_score(y_test, y_pred)
    test_auc = roc_auc_score(y_test, y_pred_proba)
    
    # Calculate metrics for train set
    train_accuracy = accuracy_score(y_train, y_train_pred)
    train_precision = precision_score(y_train, y_train_pred)
    train_recall = recall_score(y_train, y_train_pred)
    train_f1 = f1_score(y_train, y_train_pred)
    train_auc = roc_auc_score(y_train, y_train_pred_proba)
    
    print(f"\nTEST SET PERFORMANCE:")
    print(f"Accuracy:  {test_accuracy:.4f}")
    print(f"Precision: {test_precision:.4f}")
    print(f"Recall:    {test_recall:.4f}")
    print(f"F1-Score:  {test_f1:.4f}")
    print(f"AUC-ROC:   {test_auc:.4f}")
    
    print(f"\nTRAIN SET PERFORMANCE:")
    print(f"Accuracy:  {train_accuracy:.4f}")
    print(f"Precision: {train_precision:.4f}")
    print(f"Recall:    {train_recall:.4f}")
    print(f"F1-Score:  {train_f1:.4f}")
    print(f"AUC-ROC:   {train_auc:.4f}")
    
    # Check for overfitting
    print(f"\nOVERFITTING CHECK:")
    print(f"Train-Test Accuracy Diff:  {train_accuracy - test_accuracy:.4f}")
    print(f"Train-Test AUC Diff:       {train_auc - test_auc:.4f}")
    
    # Detailed classification report
    print(f"\nDETAILED CLASSIFICATION REPORT:")
    print(classification_report(y_test, y_pred, target_names=['No Heart Disease', 'Heart Disease']))
    
    return {
        'test_accuracy': test_accuracy,
        'test_precision': test_precision,
        'test_recall': test_recall,
        'test_f1': test_f1,
        'test_auc': test_auc,
        'train_accuracy': train_accuracy,
        'train_auc': train_auc,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }

def analyze_feature_importance(model, X, save_plot=True):
    """Analyze and visualize feature importance."""
    print("\nFEATURE IMPORTANCE ANALYSIS:")
    
    # Get feature importance
    feature_importance = model.get_feature_importance()
    feature_names = X.columns
    
    # Create feature importance DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    print(importance_df.head(10))
    
    if save_plot:
        # Plot feature importance
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 1, 1)
        sns.barplot(data=importance_df.head(10), x='importance', y='feature', palette='viridis')
        plt.title('Top 10 Feature Importance (CatBoost)', fontsize=14, fontweight='bold')
        plt.xlabel('Importance Score')
        plt.ylabel('Features')
        
        plt.subplot(2, 1, 2)
        sns.barplot(data=importance_df, x='importance', y='feature', palette='viridis')
        plt.title('All Features Importance (CatBoost)', fontsize=14, fontweight='bold')
        plt.xlabel('Importance Score')
        plt.ylabel('Features')
        
        plt.tight_layout()
        plt.savefig('catboost_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    return importance_df

def create_evaluation_plots(y_test, y_pred, y_pred_proba, test_auc, save_plot=True):
    """Create evaluation plots: confusion matrix, ROC curve, and prediction distribution."""
    if save_plot:
        plt.figure(figsize=(15, 5))
        
        # Confusion Matrix
        plt.subplot(1, 3, 1)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['No Heart Disease', 'Heart Disease'],
                    yticklabels=['No Heart Disease', 'Heart Disease'])
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        
        # ROC Curve
        plt.subplot(1, 3, 2)
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, color='darkblue', lw=2, label=f'ROC Curve (AUC = {test_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        # Prediction Distribution
        plt.subplot(1, 3, 3)
        plt.hist(y_pred_proba[y_test == 0], bins=30, alpha=0.7, label='No Heart Disease', color='lightblue')
        plt.hist(y_pred_proba[y_test == 1], bins=30, alpha=0.7, label='Heart Disease', color='lightcoral')
        plt.xlabel('Predicted Probability')
        plt.ylabel('Frequency')
        plt.title('Prediction Probability Distribution', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('catboost_evaluation_plots.png', dpi=300, bbox_inches='tight')
        plt.show()

def perform_cross_validation(X, y, categorical_indices):
    """Perform cross-validation for robust model evaluation."""
    print("\nPerforming cross-validation...")
    
    # Use StratifiedKFold for better evaluation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Create a new model for CV
    cv_model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.1,
        depth=6,
        l2_leaf_reg=3,
        cat_features=categorical_indices,
        random_seed=42,
        verbose=False
    )
    
    cv_scores = cross_val_score(cv_model, X, y, cv=cv, scoring='roc_auc')
    
    print(f"\nCROSS-VALIDATION RESULTS:")
    print(f"CV AUC Scores: {cv_scores}")
    print(f"Mean CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return cv_scores

def show_example_predictions(model, X_test, y_test, n_samples=5):
    """Show example predictions on test data."""
    print("\nEXAMPLE PREDICTIONS:")
    print("-" * 40)
    
    # Take a few samples from test set for demonstration
    sample_indices = list(range(min(n_samples, len(X_test))))
    for i, idx in enumerate(sample_indices):
        sample_data = X_test.iloc[idx:idx+1]
        actual = y_test.iloc[idx]
        predicted = model.predict(sample_data)[0]
        probability = model.predict_proba(sample_data)[0, 1]
        
        print(f"\nSample {i+1}:")
        print(f"Actual: {'Heart Disease' if actual == 1 else 'No Heart Disease'}")
        print(f"Predicted: {'Heart Disease' if predicted == 1 else 'No Heart Disease'}")
        print(f"Probability of Heart Disease: {probability:.3f}")
        print(f"Patient Data: Age={sample_data['age'].values[0]}, "
              f"Sex={'Male' if sample_data['sex'].values[0] == 1 else 'Female'}, "
              f"Chest Pain Type={sample_data['Chest pain type'].values[0]}")
        
        # Show if prediction is correct
        if predicted == actual:
            print("✓ Correct prediction")
        else:
            print("✗ Incorrect prediction")

def main():
    """Main execution function."""
    print("="*80)
    print("CATBOOST HEART DISEASE CLASSIFICATION")
    print("="*80)
    
    # Load and preprocess data
    df = load_and_preprocess_data()
    
    # Identify features
    categorical_features, numerical_features = identify_features(df)
    
    # Prepare data
    X_train, X_test, y_train, y_test, categorical_indices = prepare_data(df, categorical_features)
    
    # Train model
    model = train_catboost_model(X_train, y_train, X_test, y_test, categorical_indices)
    
    # Evaluate model
    metrics = evaluate_model(model, X_train, y_train, X_test, y_test)
    
    # Analyze feature importance
    importance_df = analyze_feature_importance(model, X_train)
    
    # Create evaluation plots
    create_evaluation_plots(y_test, metrics['y_pred'], metrics['y_pred_proba'], metrics['test_auc'])
    
    # Perform cross-validation
    cv_scores = perform_cross_validation(df.drop('target', axis=1), df['target'], categorical_indices)
    
    # Show example predictions
    show_example_predictions(model, X_test, y_test)
    
    # Save the model
    print("\nSaving the model...")
    model.save_model('catboost_heart_disease_model.cbm')
    print("Model saved as 'catboost_heart_disease_model.cbm'")
    
    # Final summary
    print("\n" + "="*60)
    print("FINAL MODEL SUMMARY")
    print("="*60)
    print(f"Model Type: CatBoost Classifier")
    print(f"Test Accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Test AUC: {metrics['test_auc']:.4f}")
    print(f"CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"Features Used: {len(X_train.columns)}")
    print(f"Training Samples: {len(X_train)}")
    print(f"Test Samples: {len(X_test)}")
    print("\nTop 3 Most Important Features:")
    for i, (feature, importance) in enumerate(importance_df.head(3).values):
        print(f"{i+1}. {feature}: {importance:.2f}")
    
    print("\n" + "="*60)
    print("CLASSIFICATION COMPLETED SUCCESSFULLY!")
    print("="*60)

if __name__ == "__main__":
    main()

