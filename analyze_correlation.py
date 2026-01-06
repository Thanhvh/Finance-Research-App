import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Read data
df = pd.read_csv('data_final.csv')

# Define variables
independent_vars = ['UDIV', 'RDIV', 'HHI_UD', 'HHI_RD']
control_vars = ['SIZE', 'LEV', 'ROA', 'AGE', 'MTB', 'SLACK', 'L_GROWTH']
# Note: L_GROWTH has missing values, we need to handle them (e.g., dropna for correlation)
all_vars = independent_vars + control_vars

# Select data
data_corr = df[all_vars].dropna()

# Calculate correlation matrix
corr_matrix = data_corr.corr()

# Create a mask for the upper triangle (optional, but standard for scientific papers)
# User asked for a heatmap, didn't specify triangle. Full square is often easier to read for full interactions.
# User requirement: "Thể hiện màu sắc khác nhau khi tương quan giữa các biến lớn hơn 50%"
# I will use a custom colormap or just a standard diverging one where 0.5 is distinct.
# Let's use a diverging palette and maybe annotate values > 0.5 with a different color text or just rely on the fill.
# A custom cmap with a sharp transition at 0.5 might be what they mean, but usually just a strong color is enough.
# Let's try to highlight high correlations.

plt.figure(figsize=(12, 10))
sns.set_theme(style="white")

# Define a custom color palette or just use 'coolwarm' or 'RdBu_r'
# 'vmax' and 'vmin' control the range.
# I'll simply use a standard high-contrast palette.
heatmap = sns.heatmap(corr_matrix, 
            annot=True, 
            fmt=".2f", 
            cmap='RdBu_r', 
            vmin=-1, vmax=1, 
            center=0,
            square=True, 
            linewidths=.5, 
            cbar_kws={"shrink": .5})

# Highlight high correlation (> 0.5 or < -0.5)
# Loop over the text annotations and change color/weight if value > 0.5
for text in heatmap.texts:
    try:
        val = float(text.get_text())
        if abs(val) > 0.5 and abs(val) < 1.0: # Exclude diagonal
            text.set_weight('bold')
            text.set_color('yellow') # Make it pop on dark background
            text.set_fontsize(11)
    except ValueError:
        pass

plt.title('Correlation Matrix Heatmap\n(Bold/Yellow indicates |correlation| > 0.5)', fontsize=16)
plt.tight_layout()

# Save artifact
plt.savefig('correlation_heatmap.png', dpi=300)
print("Heatmap saved to correlation_heatmap.png")

# Calculate VIF as well since it's the next logical step and requested in task
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

# We usually run VIF on the set of variables used in a SPECIFIC regression.
# If we include both UDIV and HHI_UD, they are highly correlated by definition.
# I will report VIF for separate sets if needed, or just the full set to show the issue.
X = add_constant(data_corr)
vif_data = pd.DataFrame()
vif_data["Variable"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]

print("\n" + "="*60)
print("VARIANCE INFLATION FACTOR (VIF)")
print("Note: High VIF (> 10) indicates high multicollinearity.")
print("Expect high VIF between UDIV/RDIV and their HHI counterparts.")
print("="*60)
print(vif_data.round(2))
