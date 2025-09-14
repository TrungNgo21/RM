import pandas as pd
# ADASYN (Adaptive Synthetic Sampling) Implementation

from imblearn.over_sampling import ADASYN
import numpy as np
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# Install imblearn if not available
print("="*80)
print("ADASYN (ADAPTIVE SYNTHETIC SAMPLING) IMPLEMENTATION")
print("="*80)

try:
    from imblearn.over_sampling import ADASYN
    print("✓ imblearn library is available")
except ImportError:
    print("Installing imbalanced-learn library...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'imbalanced-learn'])
    from imblearn.over_sampling import ADASYN
    print("✓ imblearn library installed and imported")

df = pd.read_csv('keep_chol_keep_dup.csv')

# df.loc[df['target'] == 2, 'target'] = 1

X = df.drop('target', axis=1)
y = df['target']

print(f"\nOriginal dataset shape: {X.shape}")
print(f"Original target distribution:")
print(y.value_counts().sort_index())

# Current class distribution
class_0_count = (y == 0).sum()
class_1_count = (y == 1).sum()
total_samples = len(y)

print(f"\nClass distribution analysis:")
print(f"Class 0 (No Heart Disease): {class_0_count:4d} ({class_0_count/total_samples*100:5.1f}%)")
print(f"Class 1 (Heart Disease):    {class_1_count:4d} ({class_1_count/total_samples*100:5.1f}%)")
print(f"Imbalance ratio (Class 1 / Class 0): {class_1_count/class_0_count:.2f}")

print(f"\nWe need to oversample Class 0 (No Heart Disease) to balance the dataset.")


print(df.head())

# Prepare data for ADASYN - need to encode categorical variables for the algorithm
print("Preparing data for ADASYN...")

# Create a copy of the features for ADASYN processing
X_for_adasyn = X.copy()

# ADASYN requires numerical data, so we need to encode categorical variables
label_encoders = {}
categorical_columns = ['sex', 'Chest pain type', 'resting ecg', 'ST slope']

print(f"\nEncoding categorical variables for ADASYN:")
for col in categorical_columns:
    if col in X_for_adasyn.columns:
        print(f"  Encoding {col}...")
        le = LabelEncoder()
        X_for_adasyn[col] = le.fit_transform(X_for_adasyn[col].astype(str))
        label_encoders[col] = le
        print(f"    {col}: {len(le.classes_)} unique values -> {list(range(len(le.classes_)))}")

print(f"\nFeatures ready for ADASYN:")
print(f"Shape: {X_for_adasyn.shape}")
print(f"Data types:")
for col in X_for_adasyn.columns:
    dtype = X_for_adasyn[col].dtype
    unique_vals = len(X_for_adasyn[col].unique())
    print(f"  {col}: {dtype} ({unique_vals} unique values)")

# Verify no missing values or non-finite values
if X_for_adasyn.isnull().sum().sum() > 0:
    print(f"\nWarning: Found missing values!")
    print(X_for_adasyn.isnull().sum())
else:
    print(f"\n✓ No missing values found")

# Check for infinite values
inf_check = np.isinf(X_for_adasyn.select_dtypes(include=[np.number])).sum().sum()
if inf_check > 0:
    print(f"Warning: Found infinite values!")
else:
    print(f"✓ No infinite values found")


# Apply ADASYN to oversample the minority class (target 0)
print("Applying ADASYN to oversample Class 0 (No Heart Disease)...")

# Initialize ADASYN
# random_state for reproducibility
# sampling_strategy can be 'auto', 'minority', 'not minority', 'not majority', 'all', or a dict
# We want to oversample class 0 to match class 1, so we'll use a dictionary

# Calculate target sampling strategy
target_count = class_1_count  # We want class 0 to match class 1
sampling_strategy = {0: target_count}  # Oversample class 0 to match class 1

print(f"\nADASYN Configuration:")
print(f"  Target class to oversample: 0 (No Heart Disease)")
print(f"  Current class 0 count: {class_0_count}")
print(f"  Target class 0 count: {target_count}")
print(f"  Samples to generate: {target_count - class_0_count}")
print(f"  Sampling strategy: {sampling_strategy}")

# Initialize ADASYN with parameters
adasyn = ADASYN(
    sampling_strategy=sampling_strategy,
    random_state=42,
    n_neighbors=5,  # Number of nearest neighbors to use
)

try:
    # Apply ADASYN
    print(f"\nApplying ADASYN...")
    X_resampled, y_resampled = adasyn.fit_resample(X_for_adasyn, y)
    
    print(f"✓ ADASYN completed successfully!")
    
    # Show results
    print(f"\nADASYN Results:")
    print(f"Original dataset shape: {X_for_adasyn.shape}")
    print(f"Resampled dataset shape: {X_resampled.shape}")
    print(f"New samples generated: {X_resampled.shape[0] - X_for_adasyn.shape[0]}")
    
    print(f"\nClass distribution after ADASYN:")
    resampled_counts = pd.Series(y_resampled).value_counts().sort_index()
    total_resampled = len(y_resampled)
    
    for class_label in [0, 1]:
        count = resampled_counts[class_label]
        percentage = count / total_resampled * 100
        print(f"Class {class_label}: {count:4d} ({percentage:5.1f}%)")
    
    # Check if balanced
    class_0_new = resampled_counts[0]
    class_1_new = resampled_counts[1]
    balance_ratio = class_1_new / class_0_new
    print(f"\nBalance ratio (Class 1 / Class 0): {balance_ratio:.3f}")
    
    if abs(balance_ratio - 1.0) < 0.05:
        print("✓ Dataset is now well balanced!")
    else:
        print(f"→ Dataset balance improved (target ratio: 1.0)")
        
except Exception as e:
    print(f"✗ ADASYN failed with error: {str(e)}")
    print(f"This might be due to data characteristics or parameter settings.")
    
    # Try with different parameters
    print(f"\nTrying ADASYN with adjusted parameters...")
    try:
        adasyn_alt = ADASYN(
            sampling_strategy='auto',  # Let ADASYN decide
            random_state=42,
            n_neighbors=3,  # Reduce neighbors
        )
        X_resampled, y_resampled = adasyn_alt.fit_resample(X_for_adasyn, y)
        print(f"✓ Alternative ADASYN configuration succeeded!")
        
        # Show results for alternative approach
        print(f"\nAlternative ADASYN Results:")
        print(f"Resampled dataset shape: {X_resampled.shape}")
        
        resampled_counts = pd.Series(y_resampled).value_counts().sort_index()
        total_resampled = len(y_resampled)
        
        for class_label in [0, 1]:
            count = resampled_counts[class_label]
            percentage = count / total_resampled * 100
            print(f"Class {class_label}: {count:4d} ({percentage:5.1f}%)")
            
    except Exception as e2:
        print(f"✗ Alternative ADASYN also failed: {str(e2)}")
        print(f"Will proceed with original data.")
        X_resampled, y_resampled = X_for_adasyn, y

# Save the resampled data to CSV file
if 'X_resampled' in locals() and 'y_resampled' in locals():
    print(f"\n" + "="*60)
    print("SAVING RESAMPLED DATA TO CSV")
    print("="*60)
    
    # Convert back to original categorical format for interpretability
    X_resampled_df = pd.DataFrame(X_resampled, columns=X_for_adasyn.columns)
    
    # Decode categorical variables back to original format
    print("Converting encoded categorical variables back to original format...")
    for col in categorical_columns:
        if col in X_resampled_df.columns and col in label_encoders:
            print(f"  Decoding {col}...")
            # Handle potential new values that might be outside the original range
            encoded_values = X_resampled_df[col].round().astype(int)
            # Clip values to valid range for the encoder
            max_val = len(label_encoders[col].classes_) - 1
            encoded_values = np.clip(encoded_values, 0, max_val)
            X_resampled_df[col] = label_encoders[col].inverse_transform(encoded_values)
    
    # Combine features and target
    resampled_df = X_resampled_df.copy()
    resampled_df['target'] = y_resampled
    
    # Generate output filename
    output_filename = 'Heart_Attack_ADASYN_upsampled-base.csv'
    output_path = f'catboost/{output_filename}'
    
    # Save to CSV
    try:
        resampled_df.to_csv(output_path, index=False)
        print(f"✓ Resampled data saved successfully!")
        print(f"  Output file: {output_path}")
        print(f"  Shape: {resampled_df.shape}")
        print(f"  Features: {resampled_df.shape[1] - 1}")
        print(f"  Samples: {resampled_df.shape[0]}")
        
        # Show final distribution
        print(f"\nFinal target distribution in saved file:")
        final_counts = resampled_df['target'].value_counts().sort_index()
        total_final = len(resampled_df)
        
        for class_label in [0, 1]:
            count = final_counts[class_label]
            percentage = count / total_final * 100
            print(f"  Class {class_label}: {count:4d} ({percentage:5.1f}%)")
        
        # Show sample of the data
        print(f"\nSample of saved data:")
        print(resampled_df.head())
        
        print(f"\n✓ ADASYN upsampling completed and saved to: {output_path}")
        
    except Exception as e:
        print(f"✗ Error saving to CSV: {str(e)}")
        print(f"Data shape: {resampled_df.shape}")
        print(f"Attempted path: {output_path}")
        
else:
    print(f"\n✗ No resampled data available to save.")


