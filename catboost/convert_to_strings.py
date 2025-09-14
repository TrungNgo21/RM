#!/usr/bin/env python3
"""
Script to convert numerical codes back to descriptive string values in heart disease dataset.
Processes the following variables:
- cp (chest pain type): 1-4 to descriptive strings
- sex: 1/0 to male/female  
- restecg (resting ECG): 0-2 to descriptive strings
- slope (ST slope): 1-3 to descriptive strings
"""

import pandas as pd
import os
import sys

def convert_codes_to_strings(df):
    """
    Convert numerical codes to descriptive strings for specified columns.
    
    Args:
        df (pd.DataFrame): Input dataframe with numerical codes
        
    Returns:
        pd.DataFrame: Dataframe with converted string values
    """
    # Create a copy to avoid modifying original
    df_converted = df.copy()
    
    # Mapping for chest pain type (cp)
    cp_mapping = {
        1: "typical",
        2: "atypical", 
        3: "non-anginal",
        4: "asymptomatic"
    }
    
    # Mapping for sex
    sex_mapping = {
        1: "male",
        0: "female"
    }
    
    # Mapping for resting ECG (restecg)
    restecg_mapping = {
        0: "normal",
        1: "having ST-T wave abnormality (T wave inversions and/or ST elevation or depression of > 0.05 mV)",
        2: "showing probable or definite left ventricular hypertrophy by Estes' criteria"
    }
    
    # Mapping for ST slope
    slope_mapping = {
        1: "upsloping",
        2: "flat", 
        3: "downsloping"
    }
    
    # Apply conversions based on available columns
    
    # Handle chest pain type - check for different possible column names
    chest_pain_cols = ['cp', 'Chest pain type', 'chest_pain_type']
    for col in chest_pain_cols:
        if col in df_converted.columns:
            df_converted[col] = df_converted[col].map(cp_mapping).fillna(df_converted[col])
            print(f"Converted {col} column from numerical codes to descriptive strings")
            break
    
    # Handle sex
    if 'sex' in df_converted.columns:
        df_converted['sex'] = df_converted['sex'].map(sex_mapping).fillna(df_converted['sex'])
        print("Converted sex column from numerical codes to descriptive strings")
    
    # Handle resting ECG - check for different possible column names  
    restecg_cols = ['restecg', 'resting ecg', 'resting_ecg']
    for col in restecg_cols:
        if col in df_converted.columns:
            df_converted[col] = df_converted[col].map(restecg_mapping).fillna(df_converted[col])
            print(f"Converted {col} column from numerical codes to descriptive strings")
            break
    
    # Handle ST slope - check for different possible column names
    slope_cols = ['slope', 'ST slope', 'ST_slope', 'st_slope']
    for col in slope_cols:
        if col in df_converted.columns:
            df_converted[col] = df_converted[col].map(slope_mapping).fillna(df_converted[col])
            print(f"Converted {col} column from numerical codes to descriptive strings")
            break
    
    return df_converted

def process_csv_file(input_file):
    """
    Process a single CSV file and create a modified version with string conversions.
    
    Args:
        input_file (str): Path to input CSV file
        
    Returns:
        str: Path to output file
    """
    try:
        # Read the CSV file
        print(f"Reading {input_file}...")
        df = pd.read_csv(input_file)
        
        print(f"Original dataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        # Convert codes to strings
        df_converted = convert_codes_to_strings(df)
        
        # Generate output filename
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        output_dir = os.path.dirname(input_file)
        output_file = os.path.join(output_dir, f"{base_name}-modified.csv")
        
        # Save the converted dataset
        df_converted.to_csv(output_file, index=False)
        print(f"Converted dataset saved to: {output_file}")
        
        # Show sample of converted data
        print("\nSample of converted data:")
        print(df_converted.head())
        
        return output_file
        
    except Exception as e:
        print(f"Error processing {input_file}: {str(e)}")
        return None

def main():
    """Main function to process heart disease datasets."""
    
    # Define the datasets to process
    datasets = [
        "keep-chol-keep-dup-upsample.csv", 
    ]
    
    print("Heart Disease Dataset String Conversion Tool")
    print("=" * 50)
    print("Converting numerical codes to descriptive strings for:")
    print("- cp (chest pain type): 1-4 → descriptive strings")
    print("- sex: 1/0 → male/female")
    print("- restecg: 0-2 → descriptive strings") 
    print("- slope: 1-3 → descriptive strings")
    print("=" * 50)
    
    processed_files = []
    
    for dataset in datasets:
        if os.path.exists(dataset):
            print(f"\nProcessing: {dataset}")
            output_file = process_csv_file(dataset)
            if output_file:
                processed_files.append(output_file)
        else:
            print(f"File not found: {dataset}")
    
    print(f"\n{'='*50}")
    print("Processing complete!")
    print(f"Successfully processed {len(processed_files)} files:")
    for file in processed_files:
        print(f"  - {file}")

if __name__ == "__main__":
    main()
