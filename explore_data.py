# -*- coding: utf-8 -*-
"""
Data Exploration Script for Panel Data Analysis
"""
import pandas as pd
import numpy as np

# Read data
df = pd.read_csv('data_final.csv')

print("="*60)
print("DATA INFORMATION")
print("="*60)
print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")

print("Column names:")
for i, col in enumerate(df.columns, 1):
    print(f"{i:2d}. {col}")

print("\n" + "="*60)
print("SAMPLE DATA (First 10 rows)")
print("="*60)
print(df.head(10))

print("\n" + "="*60)
print("DATA TYPES")
print("="*60)
print(df.dtypes)

print("\n" + "="*60)
print("DESCRIPTIVE STATISTICS")
print("="*60)
print(df.describe())

print("\n" + "="*60)
print("MISSING VALUES")
print("="*60)
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing_Count': missing,
    'Missing_Percent': missing_pct
})
print(missing_df[missing_df['Missing_Count'] > 0])

print("\n" + "="*60)
print("UNIQUE VALUES (for potential panel identifiers)")
print("="*60)
for col in df.columns[:10]:  # Check first 10 columns
    n_unique = df[col].nunique()
    print(f"{col}: {n_unique} unique values")
