import pandas as pd
import numpy as np

# Read data
df = pd.read_csv('data_final.csv')

# Select numerical columns (excluding firm_id and year if they are just identifiers, 
# but usually in descriptive tables we might include them to show range, 
# however for "scientific research" we specifically focus on analysis variables.
# Based on user request "tất cả các biến số", I will include all but usually we drop ID).
# Let's include everything but `firm_id` for the main stats, or just everything.
# Given it's a panel, `year` is useful to see time range. `firm_id` is less useful but I will calculate for all.

# Calculate statistics
stats = df.describe().T
stats['median'] = df.median()
stats = stats[['count', 'mean', 'std', 'min', 'median', 'max']]
stats.columns = ['N', 'Mean', 'SD', 'Min', 'Median', 'Max']

# Format: 2 decimal places generally, maybe 0 for N
pd.set_option('display.float_format', lambda x: '%.3f' % x)

print("="*80)
print("DESCRIPTIVE STATISTICS (APA7 Format Prep)")
print("="*80)
print(stats)
print("="*80)

# Check for specific variables distribution for interpretation
print("\nQuick Skewness check for interpretation:")
print(df.skew())
