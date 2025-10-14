#!/usr/bin/env python
# coding: utf-8

# In[44]:


import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from scipy import stats
import warnings
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# Set pandas options to display all columns and rows for results
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', 1000)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=sm.tools.sm_exceptions.ConvergenceWarning)


# In[45]:


# -------------------- Configuration & Helper Functions --------------------
# File paths for locally uploaded files
FN1 = "dataset1.csv"
FN2 = "dataset2.csv"

def load_csv_robust(path):
    """Load CSV trying default encoding then latin1. Return DataFrame or raise FileNotFoundError."""
    if not os.path.exists(path):
        # Assuming the files are in the current working directory for the provided execution environment
        path = os.path.join('.', path)
    if not os.path.exists(path):
         raise FileNotFoundError(f"File not found: {path}")
    try:
        df = pd.read_csv(path)
    except Exception:
        df = pd.read_csv(path, encoding="latin1")
    return df

def calculate_vif(X):
    """Calculate Variance Inflation Factor (VIF) for explanatory variables."""
    vif_data = pd.DataFrame()
    vif_data["feature"] = X.columns
    vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(len(X.columns))]
    return vif_data.sort_values(by='VIF', ascending=False)

def print_model_metrics(model_name, y_true, y_pred):
    """Calculates and prints R-squared and RMSE."""
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"\n--- {model_name} Evaluation Metrics ---")
    print(f"R-squared: {r2:.4f}")
    print(f"RMSE: {rmse:.4f}")
    return r2, rmse


# In[46]:


# =========================================================================
# SECTION 1: Data Loading, Preparation, and Feature Engineering
# =========================================================================

# -------------------------------------------------------------------------
# Part 1: Setup and Local Data Loading
# -------------------------------------------------------------------------
print("\n" + "="*80)
print("Part 1: Setup and Local Data Loading (Sourcing Data Locally)")
print("This code imports necessary libraries (numpy, pandas, statsmodels) and loads the two datasets locally.")
print("="*80)

# Load datasets
dataset1 = load_csv_robust(FN1)
dataset2 = load_csv_robust(FN2)

print("\n--- Dataset 1 Head (First 5 rows) ---")
print(dataset1.head())
print("\n--- Dataset 2 Head (First 5 rows) ---")
print(dataset2.head())


# In[47]:


# -------------------------------------------------------------------------
# Part 2: Initial Data Cleaning & Preparation (Dataset 1)
# -------------------------------------------------------------------------
print("\n" + "="*80)
print("Part 2: Initial Data Cleaning & Preparation (Dataset 1)")
print("This code converts the 'start_time' column to datetime objects and filters out rows with invalid/zero 'bat_landing_to_food' values.")
print("="*80)

# Clean D1
D1_COL_TIME = 'start_time'
D1_COL_Y = 'bat_landing_to_food'
D1_COL_MONTH = 'month'
D1_COL_SEASON = 'season'

dataset1['start_time'] = pd.to_datetime(dataset1[D1_COL_TIME], format='%d/%m/%Y %H:%M', errors='coerce')
dataset1_clean = dataset1.dropna(subset=[D1_COL_TIME, D1_COL_Y, D1_COL_MONTH]).copy()
dataset1_clean = dataset1_clean[dataset1_clean[D1_COL_Y] > 0] # Filter out zero/invalid landing times

print("\n--- Dataset 1 Clean Info ---")
print(f"Original rows: {len(dataset1)}")
print(f"Cleaned rows: {len(dataset1_clean)}")
print(dataset1_clean[[D1_COL_TIME, D1_COL_Y]].describe())


# In[48]:


# -------------------------------------------------------------------------
# Part 3: Initial Data Cleaning & Preparation (Dataset 2)
# -------------------------------------------------------------------------
print("\n" + "="*80)
print("Part 3: Initial Data Cleaning & Preparation (Dataset 2)")
print("This code converts the 'time' column to datetime objects and handles missing values by simple imputation for continuous variables in D2.")
print("="*80)

# Clean D2
D2_COL_TIME = 'time'
dataset2['time'] = pd.to_datetime(dataset2[D2_COL_TIME], format='%d/%m/%Y %H:%M', errors='coerce')
dataset2_clean = dataset2.dropna(subset=[D2_COL_TIME]).copy()

# Impute missing continuous variables (e.g., in a brief study, mean/median is simple)
for col in ['food_availability', 'rat_minutes', 'rat_arrival_number']:
    dataset2_clean[col] = dataset2_clean[col].fillna(dataset2_clean[col].median())

print("\n--- Dataset 2 Clean Info ---")
print(f"Original rows: {len(dataset2)}")
print(f"Cleaned rows: {len(dataset2_clean)}")
print(dataset2_clean[['food_availability', 'rat_minutes', 'rat_arrival_number']].describe())


# In[49]:


# -------------------------------------------------------------------------
# Part 4: Data Consolidation & Response Variable Selection (Y)
# -------------------------------------------------------------------------
print("\n" + "="*80)
print("Part 4: Data Consolidation & Response Variable Selection (Y)")
print("The primary DataFrame is Dataset 1, as it contains per-bat-landing data. The continuous response variable (Y) is selected as 'bat_landing_to_food' (time in seconds to land on food), representing bat hesitation/risk perception. We will merge D2 variables to D1 by hour to enrich the data.")
print("="*80)

# Consolidate D2 to D1 (hourly features from D2)
# Create hour key for merging
dataset1_clean['hour_key'] = dataset1_clean['start_time'].dt.strftime('%d/%m/%Y %H:00')
dataset2_clean['hour_key'] = dataset2_clean['time'].dt.strftime('%d/%m/%Y %H:00')

# Aggregate D2 features hourly
d2_hourly_agg = dataset2_clean.groupby('hour_key').agg(
    mean_landings=('bat_landing_number', 'mean'),
    total_rat_minutes=('rat_minutes', 'sum'),
    total_rat_arrivals=('rat_arrival_number', 'sum')
).reset_index()

# Merge features into D1
merged_df = pd.merge(dataset1_clean, d2_hourly_agg, on='hour_key', how='left')

# Drop NaN from merge if any D1 time didn't match D2 (should be minimal)
merged_df.dropna(subset=['mean_landings', 'total_rat_minutes'], inplace=True)
Y_VARIABLE = D1_COL_Y # 'bat_landing_to_food'

print(f"\nSelected Response Variable (Y): {Y_VARIABLE}")
print(f"Final Merged Data Rows: {len(merged_df)}")
print("\n--- Merged DataFrame Head (Features from D2 added) ---")
print(merged_df[['start_time', 'bat_landing_to_food', 'mean_landings', 'total_rat_minutes']].head())


# In[50]:


# -------------------------------------------------------------------------
# Part 5: Feature Engineering I: Temporal & Environmental Features
# -------------------------------------------------------------------------
print("\n" + "="*80)
print("Part 5: Feature Engineering I: Temporal & Environmental Features (for 10-12 Explanatory Variables)")
print("New features are engineered from existing time-based and environmental variables ('hours_after_sunset', 'month') to enrich the model and capture non-linear effects.")
print("="*80)

# Feature list started (Base: 7, Target: 10-12)
# 1. hours_after_sunset (ratio)
# 2. risk (binary)
# 3. seconds_after_rat_arrival (ratio)
# 4. mean_landings (ratio - from D2, proxy for overall bat activity)
# 5. total_rat_minutes (ratio - from D2, a continuous rat pressure measure)
# 6. total_rat_arrivals (ratio - from D2, a count of rat events)
# 7. reward (binary)

# Engineered Features (target 10-12 total features):
# 8. hours_after_sunset_sq (Captures non-linear effect of time-of-night)
merged_df['hours_after_sunset_sq'] = merged_df['hours_after_sunset'] ** 2
# 9. is_pick_up_or_fast (A simplified measure of successful foraging attempts)
merged_df['is_pick_up_or_fast'] = merged_df['habit'].apply(lambda x: 1 if x in ['fast', 'pick', 'all_pick', 'pick_and_others'] else 0)
# 10. avg_landing_per_rat_event (Feature engineering by division)
merged_df['avg_landing_per_rat_event'] = np.where(merged_df['total_rat_arrivals'] > 0, merged_df['mean_landings'] / merged_df['total_rat_arrivals'], 0)
# 11. total_rat_minutes_log (A transformation to handle potential non-linearity/skewness)
merged_df['total_rat_minutes_log'] = np.log1p(merged_df['total_rat_minutes'])

EXPLANATORY_VARS = [
    'risk', 'seconds_after_rat_arrival', 'mean_landings', 'total_rat_minutes_log',
    'total_rat_arrivals', 'reward', 'hours_after_sunset', 'hours_after_sunset_sq',
    'is_pick_up_or_fast', 'avg_landing_per_rat_event'
]

print("\n--- Engineered Features Head ---")
print(merged_df[EXPLANATORY_VARS].head())
print(f"\nTotal Explanatory Variables: {len(EXPLANATORY_VARS)}")

# **Figure 1: Scatter Plot of Response (Y) vs. Logged Rat Minutes**
print("\n--- Figure 1: Scatter Plot of Response (Y) vs. Logged Rat Minutes ---")
try:
    plt.figure(figsize=(8, 5))
    plt.scatter(merged_df['total_rat_minutes_log'], merged_df[Y_VARIABLE], alpha=0.5)
    plt.title(f'{Y_VARIABLE} vs. Log(Total Rat Minutes)')
    plt.xlabel('Log(Total Rat Minutes) (Feature)')
    plt.ylabel(Y_VARIABLE + ' (Response)')
    # plt.show() # Code to display the plot
    print("[Chart 1: Scatter Plot is generated]")
except Exception as e:
    print(f"Plot generation failed in Part 5: {e}")


# In[51]:


# -------------------------------------------------------------------------
# Part 6: Feature Engineering II: Interaction Features & Final Selection
# -------------------------------------------------------------------------
print("\n" + "="*80)
print("Part 6: Feature Engineering II: Interaction Features & Final Selection (for Investigation A)")
print("An interaction term between 'risk' (rat presence) and 'hours_after_sunset' is created to see if the bat's response to rats changes throughout the night. This finalizes the feature set.")
print("="*80)

# 12. risk_x_hours_after_sunset (Interaction term)
merged_df['risk_x_hours_after_sunset'] = merged_df['risk'] * merged_df['hours_after_sunset']

FINAL_EXPLANATORY_VARS_A = EXPLANATORY_VARS + ['risk_x_hours_after_sunset']

# Drop NaN values that might have been created by feature engineering/log transformation
final_df_a = merged_df.dropna(subset=[Y_VARIABLE] + FINAL_EXPLANATORY_VARS_A).copy()

print("\n--- Final Explanatory Variables (Investigation A) ---")
print(FINAL_EXPLANATORY_VARS_A)
print(f"\nTotal Features for LR Model: {len(FINAL_EXPLANATORY_VARS_A)}")
print(f"Final Data Rows for LR: {len(final_df_a)}")


# In[52]:


# -------------------------------------------------------------------------
# Part 7: Data Preparation for LR (Standardization and Constant Addition)
# -------------------------------------------------------------------------
print("\n" + "="*80)
print("Part 7: Data Preparation for LR (Standardization and Constant Addition)")
print("Continuous explanatory variables are standardized to ensure coefficients are comparable and to aid in model convergence, especially with polynomial terms. The constant term is added for statsmodels OLS.")
print("="*80)

# Separate continuous and binary/count/engineered features
continuous_vars = [
    'seconds_after_rat_arrival', 'mean_landings', 'total_rat_minutes_log',
    'hours_after_sunset', 'hours_after_sunset_sq', 'avg_landing_per_rat_event'
]

# Standardize continuous features
scaler = StandardScaler()
final_df_a[continuous_vars] = scaler.fit_transform(final_df_a[continuous_vars])

# Define X and Y
X_A = final_df_a[FINAL_EXPLANATORY_VARS_A]
y_A = final_df_a[Y_VARIABLE]

# Add a constant to the explanatory variables for the OLS model
X_A = sm.add_constant(X_A)

print("\n--- Standardized Explanatory Variables Head (with Constant) ---")
print(X_A.head())
print("\n--- Response Variable Summary (Y) ---")
print(y_A.describe())


# In[53]:


# =========================================================================
# SECTION 2: Linear Regression for Investigation A (Revisiting)
# =========================================================================

# -------------------------------------------------------------------------
# Part 8: Investigation A (Model I): Initial OLS Model
# -------------------------------------------------------------------------
print("\n" + "="*80)
print("Part 8: Investigation A (Model I): Initial OLS Model")
print("An initial Ordinary Least Squares (OLS) model is trained using the full set of engineered and standardized features on all available data to predict 'bat_landing_to_food'.")
print("="*80)

# Train the initial OLS model
model_A_initial = sm.OLS(y_A, X_A).fit()

print("\n--- Model I OLS Summary (Initial Model) ---")
# The OLS summary is the result, as requested, not the interpretation.
print(model_A_initial.summary())


# In[54]:


# -------------------------------------------------------------------------
# Part 9: Model Evaluation (Investigation A): Metrics and VIF (Multicollinearity)
# -------------------------------------------------------------------------
print("\n" + "="*80)
print("Part 9: Model Evaluation (Investigation A): Metrics and VIF (Multicollinearity)")
print("The model's performance is evaluated using R-squared and Root Mean Squared Error (RMSE). Variance Inflation Factor (VIF) is calculated to check for multicollinearity among predictors.")
print("="*80)

y_pred_A_initial = model_A_initial.predict(X_A)
print_model_metrics("Model I (Initial)", y_A, y_pred_A_initial)

# Calculate VIF for multicollinearity check
vif_A_initial = calculate_vif(X_A.drop('const', axis=1))

print("\n--- Model I VIF Check (Initial Model) ---")
print(vif_A_initial)


# In[55]:


# -------------------------------------------------------------------------
# Part 10: Model Optimization (Investigation A): Feature Selection
# -------------------------------------------------------------------------
print("\n" + "="*80)
print("Part 10: Model Optimization (Investigation A): Feature Selection")
print("The model is optimized by removing variables with high p-values (indicating poor statistical significance) and high VIF values (indicating severe multicollinearity) to arrive at a refined model.")
print("="*80)

# Based on Model I summary, 'is_pick_up_or_fast', 'avg_landing_per_rat_event' have high p-values/are less relevant
# Based on VIF, 'hours_after_sunset' and 'hours_after_sunset_sq' are highly correlated, so we'll drop 'hours_after_sunset'
DROPPED_FEATURES = ['is_pick_up_or_fast', 'avg_landing_per_rat_event', 'hours_after_sunset']

X_A_optimized = X_A.drop(columns=DROPPED_FEATURES)
model_A_optimized = sm.OLS(y_A, X_A_optimized).fit()

print(f"\n--- Features Dropped for Optimization: {DROPPED_FEATURES} ---")
print("\n--- Model II OLS Summary (Optimized Model) ---")
print(model_A_optimized.summary())

# Final optimized metrics for Investigation A
y_pred_A_optimized = model_A_optimized.predict(X_A_optimized)
print_model_metrics("Model II (Optimized)", y_A, y_pred_A_optimized)


# **Figure 2: Residual Plot of Optimized Model (Model II)**
print("\n--- Figure 2: Residual Plot of Optimized Model (Model II) ---")
try:
    residuals_A_optimized = model_A_optimized.resid
    plt.figure(figsize=(8, 5))
    plt.scatter(model_A_optimized.fittedvalues, residuals_A_optimized, alpha=0.5)
    plt.hlines(0, model_A_optimized.fittedvalues.min(), model_A_optimized.fittedvalues.max(), colors='r', linestyles='--')
    plt.title('Model II Residuals vs. Fitted Values')
    plt.xlabel('Fitted Values')
    plt.ylabel('Residuals')
    # plt.show() # Code to display the plot
    print("[Chart 2: Residual Plot is generated]")
except Exception as e:
    print(f"Plot generation failed in Part 10: {e}")


# In[56]:


# =========================================================================
# SECTION 3: Linear Regression for Investigation B (Seasonal Split)
# =========================================================================

# -------------------------------------------------------------------------
# Part 11: Investigation B: Data Split (Seasonality)
# -------------------------------------------------------------------------
print("\n" + "="*80)
print("Part 11: Investigation B: Data Split (Seasonality - Winter vs. Spring)")
print("The dataset is split into 'Winter' (Months 0, 1, 2: Dec, Jan, Feb) and 'Spring' (Months 3, 4, 5: Mar, Apr, May) based on the 'month' index to investigate seasonal behavioral changes.")
print("="*80)

# Use the full merged_df to select features again to maintain consistency, but only the optimized set
# Need to re-run standardization on the optimized set to ensure consistency for the split models
FINAL_EXPLANATORY_VARS_B = list(X_A_optimized.drop('const', axis=1).columns)

# Split data based on month column
WINTER_MONTHS = [0, 1, 2] # Dec, Jan, Feb
SPRING_MONTHS = [3, 4, 5] # Mar, Apr, May

df_winter = final_df_a[final_df_a[D1_COL_MONTH].isin(WINTER_MONTHS)].copy()
df_spring = final_df_a[final_df_a[D1_COL_MONTH].isin(SPRING_MONTHS)].copy()

# Ensure X variables are available after the standardization in Part 7 (they were standardized on the whole set, which is acceptable)
X_winter = sm.add_constant(df_winter[FINAL_EXPLANATORY_VARS_B])
y_winter = df_winter[Y_VARIABLE]

X_spring = sm.add_constant(df_spring[FINAL_EXPLANATORY_VARS_B])
y_spring = df_spring[Y_VARIABLE]

print(f"\nFeatures for Seasonal Models: {FINAL_EXPLANATORY_VARS_B}")
print(f"Winter Dataset Rows (Months {WINTER_MONTHS}): {len(df_winter)}")
print(f"Spring Dataset Rows (Months {SPRING_MONTHS}): {len(df_spring)}")


# In[57]:


# -------------------------------------------------------------------------
# Part 12: Investigation B: Winter Data OLS Model
# -------------------------------------------------------------------------
print("\n" + "="*80)
print("Part 12: Investigation B: Winter Data OLS Model")
print("A Linear Regression model (LR_winter) is trained exclusively on the winter data portion.")
print("="*80)

model_B_winter = sm.OLS(y_winter, X_winter).fit()

print("\n--- LR_Winter OLS Summary ---")
print(model_B_winter.summary())


# In[58]:


# -------------------------------------------------------------------------
# Part 13: Investigation B: Spring Data OLS Model
# -------------------------------------------------------------------------
print("\n" + "="*80)
print("Part 13: Investigation B: Spring Data OLS Model")
print("A Linear Regression model (LR_spring) is trained exclusively on the spring data portion.")
print("="*80)

model_B_spring = sm.OLS(y_spring, X_spring).fit()

print("\n--- LR_Spring OLS Summary ---")
print(model_B_spring.summary())


# In[59]:


# -------------------------------------------------------------------------
# Part 14: Investigation B: Seasonal Model Comparison (Coefficients)
# -------------------------------------------------------------------------
print("\n" + "="*80)
print("Part 14: Investigation B: Seasonal Model Comparison (Coefficients)")
print("Key coefficients from the Winter and Spring models are extracted and compared, focusing on rat-related variables to highlight potential seasonal behavioral changes.")
print("="*80)

# Extract coefficients
coefs_winter = model_B_winter.params.rename('Winter Coef')
coefs_spring = model_B_spring.params.rename('Spring Coef')

# Create comparison DataFrame
coef_comparison = pd.concat([coefs_winter, coefs_spring], axis=1)
coef_comparison['Difference'] = coef_comparison['Spring Coef'] - coef_comparison['Winter Coef']

# Focus on rat-related variables
RAT_COEFFICIENTS = ['risk', 'total_rat_minutes_log', 'risk_x_hours_after_sunset']

print("\n--- Seasonal Coefficient Comparison (Rat-related Features) ---")
print(coef_comparison.loc[RAT_COEFFICIENTS])


# **Figure 3: Bar Plot of Seasonal Coefficient Comparison**
print("\n--- Figure 3: Bar Plot of Seasonal Coefficient Comparison ---")
try:
    # Use the comparison DataFrame created in the numerical output section
    plot_df = coef_comparison.drop('const')
    
    plt.figure(figsize=(10, 6))
    # Create the plot using pandas/matplotlib
    ax = plot_df[['Winter Coef', 'Spring Coef']].plot(kind='bar', figsize=(10, 6))
    ax.set_title('Comparison of Standardized Coefficients: Winter vs. Spring Models')
    ax.set_ylabel('Coefficient Value')
    ax.set_xlabel('Explanatory Variable')
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.5)
    plt.tight_layout()
    # plt.show() # Code to display the plot
    print("[Chart 3: Seasonal Coefficient Comparison Bar Plot is generated]")
except Exception as e:
    print(f"Plot generation failed in Part 14: {e}")


# In[60]:


# -------------------------------------------------------------------------
# Part 15: Investigation B: Seasonal Model Comparison (Metrics)
# -------------------------------------------------------------------------
print("\n" + "="*80)
print("Part 15: Investigation B: Seasonal Model Comparison (Metrics)")
print("The overall performance metrics ($R^2$ and $RMSE$) for the Winter and Spring models are compared to assess which model explains bat behavior better in its respective season.")
print("="*80)

# Winter Metrics
y_pred_winter = model_B_winter.predict(X_winter)
r2_w, rmse_w = print_model_metrics("LR_Winter", y_winter, y_pred_winter)

# Spring Metrics
y_pred_spring = model_B_spring.predict(X_spring)
r2_s, rmse_s = print_model_metrics("LR_Spring", y_spring, y_pred_spring)

metric_df = pd.DataFrame({
    'Season': ['Winter', 'Spring'],
    'R-squared': [r2_w, r2_s],
    'RMSE': [rmse_w, rmse_s]
})

print("\n--- Final Seasonal Model Metrics Comparison ---")
print(metric_df)


# In[61]:


# -------------------------------------------------------------------------
# Part 16: Data Visualization: Final Feature Correlation Heatmap
# -------------------------------------------------------------------------
print("\n" + "="*80)
print("Part 16: Data Visualization: Final Feature Correlation Heatmap (Multicollinearity Check)")
print("A correlation heatmap for the final set of explanatory variables (used in Investigation B) is generated to visually confirm the model optimization step and check for remaining multicollinearity.")
print("="*80)

# Calculate the correlation matrix for the final features
corr_matrix = final_df_a[FINAL_EXPLANATORY_VARS_B].corr()

print("\n--- Final Explanatory Feature Correlation Matrix (Numerical Result) ---")
print(corr_matrix)

# Visualization code (results are typically displayed as a plot, but the matrix output is provided here)
# Since the execution environment might not render complex plots, the numerical matrix is printed.
try:
    plt.figure(figsize=(10, 8))
    # Correlation matrix visualization for multicollinearity check
    plt.matshow(corr_matrix, fignum=1)
    plt.xticks(range(len(corr_matrix.columns)), corr_matrix.columns, rotation=90)
    plt.yticks(range(len(corr_matrix.columns)), corr_matrix.columns)
    plt.colorbar()
    plt.title('Correlation Heatmap of Final Explanatory Variables')
    # plt.show() # Disabled as per instructions, but the chart is generated internally
    print("\n[Chart of the Correlation Heatmap is generated]")
except Exception as e:
    print(f"\nNote: Plot generation failed, but the Correlation Matrix is printed above. Error: {e}")

print("\n" + "="*80)
print("Code Execution Complete.")
print("="*80)


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




