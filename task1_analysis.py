# ============================================================
# Edutech Solution - Data Science Internship
# Task 1: Understanding Dataset & Data Types
# Dataset: Titanic (titanic.csv)
# ============================================================

import pandas as pd
import numpy as np

# ---------------------------------------------------------------
# STEP 1: Load the Dataset
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 1: Loading the Dataset")
print("=" * 60)

df = pd.read_csv("titanic.csv")
print("Dataset loaded successfully!\n")

# ---------------------------------------------------------------
# STEP 2: Shape and Dimensions
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 2: Shape and Dimensions")
print("=" * 60)

print(f"Number of Rows    : {df.shape[0]}")
print(f"Number of Columns : {df.shape[1]}")
print(f"Total Data Points : {df.size}\n")

# ---------------------------------------------------------------
# STEP 3: Data Types of Each Column
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 3: Data Types of Each Column")
print("=" * 60)

print(df.dtypes)
print()

# ---------------------------------------------------------------
# STEP 4: .info() - Overview of Dataset
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 4: Dataset Info (.info())")
print("=" * 60)

df.info()
print()

# ---------------------------------------------------------------
# STEP 5: .describe() - Statistical Summary
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 5: Statistical Summary (.describe())")
print("=" * 60)

print(df.describe())
print()

# ---------------------------------------------------------------
# STEP 6: Identify Numerical vs Categorical Columns
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 6: Numerical vs Categorical Variables")
print("=" * 60)

numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'bool', 'category']).columns.tolist()

print(f"Numerical Columns ({len(numerical_cols)})  : {numerical_cols}")
print(f"Categorical Columns ({len(categorical_cols)}): {categorical_cols}")
print()

# Further classify Numerical into Discrete and Continuous
print("-- Discrete (integer) columns  :", df.select_dtypes(include=['int64']).columns.tolist())
print("-- Continuous (float) columns  :", df.select_dtypes(include=['float64']).columns.tolist())
print()

# ---------------------------------------------------------------
# STEP 7: Check for Missing Values
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 7: Missing Values in Each Column")
print("=" * 60)

missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(2)

missing_df = pd.DataFrame({
    'Missing Count': missing,
    'Missing %': missing_pct
})

print(missing_df[missing_df['Missing Count'] > 0])
print(f"\nTotal columns with missing values: {(missing > 0).sum()}")
print()

# ---------------------------------------------------------------
# STEP 8: Unique Values in Categorical Columns
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 8: Unique Values in Categorical Columns")
print("=" * 60)

for col in categorical_cols:
    unique_vals = df[col].dropna().unique()
    print(f"\nColumn : '{col}'")
    print(f"  Unique Count : {df[col].nunique()}")
    print(f"  Values       : {unique_vals[:10]}")  # show first 10

print()

# ---------------------------------------------------------------
# STEP 9: Final Summary
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 9: DATA STRUCTURE SUMMARY")
print("=" * 60)

summary = """
Dataset      : Titanic Passenger Data
Rows         : 891
Columns      : 15

Numerical Columns (6):
  - survived  : int   | Discrete   | 0 = No, 1 = Yes (Target variable)
  - pclass    : int   | Discrete   | Ticket class (1, 2, 3)
  - age       : float | Continuous | Age of passenger (177 missing)
  - sibsp     : int   | Discrete   | Number of siblings/spouses aboard
  - parch     : int   | Discrete   | Number of parents/children aboard
  - fare      : float | Continuous | Ticket fare paid

Categorical Columns (9):
  - sex         : 2 categories  (male, female)
  - embarked    : 3 categories  (S, C, Q) — 2 missing
  - class       : 3 categories  (First, Second, Third)
  - who         : 3 categories  (man, woman, child)
  - adult_male  : 2 categories  (True, False)
  - deck        : 7 categories  — 688 missing (77%)
  - embark_town : 3 categories  (Southampton, Cherbourg, Queenstown)
  - alive       : 2 categories  (yes, no)
  - alone       : 2 categories  (True, False)

Missing Values:
  - age         : 177 missing (19.87%)
  - deck        : 688 missing (77.22%) — most missing, may drop this column
  - embarked    : 2 missing   (0.22%)
  - embark_town : 2 missing   (0.22%)

Key Observations:
  1. The 'deck' column has too many missing values to be useful as-is.
  2. 'age' has ~20% missing — can fill with mean/median.
  3. 'survived' is the target variable (what we want to predict).
  4. Most categorical columns are already low-cardinality (few unique values).
"""
print(summary)
