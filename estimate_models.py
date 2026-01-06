import pandas as pd
import numpy as np
from linearmodels.panel import PanelOLS, RandomEffects
import statsmodels.api as sm
from scipy import stats

# Read data
df = pd.read_csv('data_final.csv')

# Set index for panel data
df = df.set_index(['firm_id', 'year'])

# Define variables
y_var = 'GROWTH'
x_vars = ['RDIV', 'UDIV', 'SIZE', 'LEV', 'ROA', 'AGE', 'MTB', 'SLACK']
# Note: Excluding L_GROWTH for standard static FE/RE to avoid Nickell bias unless explicitly requested or using GMM.
# However, usually in simple requests users might expect all available controls.
# Let's check the missing data for L_GROWTH. If we use it, we drop 470 rows.
# Given the user said "Toàn bộ các biến kiểm soát", and L_GROWTH is in the file, I will include it but be careful.
# Actually, let's stick to the main structural controls first to keep N=5170 (balanced).
# If I include L_GROWTH, it becomes dynamic.
# I'll stick to 'SIZE', 'LEV', 'ROA', 'AGE', 'MTB', 'SLACK' which are standard. 
# "Toàn bộ các biến kiểm soát" might imply the ones I listed clearly in the descriptive table.
# I will include L_GROWTH because it was in the descriptive stats table under controls (implied or explicit).
# Let's include it and drop NA.

x_vars_all = ['RDIV', 'UDIV', 'SIZE', 'LEV', 'ROA', 'AGE', 'MTB', 'SLACK', 'L_GROWTH']
data_est = df[[y_var] + x_vars_all].dropna()

print(f"Estimation Sample Size: {len(data_est)}")

# Add constant
data_est = sm.add_constant(data_est)

# 1. Fixed Effects Model
# EntityEffects=True, TimeEffects=False (or True? usually we add Year Dummies if needed, let's stick to Entity FE)
model_fe = PanelOLS(data_est[y_var], data_est[['const'] + x_vars_all], entity_effects=True)
results_fe = model_fe.fit(cov_type='clustered', cluster_entity=True)

# 2. Random Effects Model
model_re = RandomEffects(data_est[y_var], data_est[['const'] + x_vars_all])
results_re = model_re.fit(cov_type='clustered', cluster_entity=True)

# 3. Hausman Test calculation
# H0: RE is consistent (preferred due to efficiency)
# Ha: RE is inconsistent (FE is preferred)
# Chi2 = (b_fe - b_re)' * inv(V_fe - V_re) * (b_fe - b_re)
# We exclude constant from Hausman test usually? Or include? usually exclude time-invariant.
# FE doesn't estimate time-invariant vars well (const absorbs).
# Let's use the common coeffs.
common_params = [x for x in x_vars_all]
b_fe = results_fe.params[common_params]
b_re = results_re.params[common_params]
v_fe = results_fe.cov.loc[common_params, common_params]
v_re = results_re.cov.loc[common_params, common_params]

# Note: V_fe - V_re might not be positive definite in practice, but this is the standard formula.
diff = b_fe - b_re
cov_diff = v_fe - v_re
try:
    chi2_stat = diff.T @ np.linalg.inv(cov_diff) @ diff
    df_hausman = len(common_params)
    p_value = 1 - stats.chi2.cdf(chi2_stat, df_hausman)
except:
    chi2_stat = np.nan
    p_value = np.nan
    print("Hausman matrix inversion failed or unstable.")

print("="*80)
print("FIXED EFFECTS (FE) RESULTS")
print("="*80)
print(results_fe)

print("\n" + "="*80)
print("RANDOM EFFECTS (RE) RESULTS")
print("="*80)
print(results_re)

print("\n" + "="*80)
print("HAUSMAN TEST RESULTS")
print("="*80)
print(f"Chi-Sq Statistic: {chi2_stat:.4f}")
print(f"P-value:          {p_value:.4f}")
if p_value < 0.05:
    print("Result: Reject Null Hypothesis. Fixed Effects (FE) is preferred.")
else:
    print("Result: Fail to reject Null. Random Effects (RE) is preferred.")

# Generate a consolidated table string for the report
from linearmodels.panel import compare
print("\n" + "="*80)
print("MODEL COMPARISON")
print("="*80)
print(compare({'Fixed Effects': results_fe, 'Random Effects': results_re}))

