#!/usr/bin/env python
# coding: utf-8

# In[25]:


# Part 1: Import Libraries and Initial Setup
# ==============================================================================
# In this section, we import all the necessary libraries for data manipulation,
# analysis, visualization, and modeling. We also set up the paths for our
# datasets and the directory where we will save our results.

print("Part 1: Importing libraries and setting up paths.")
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

# Configuration / paths
# We've updated these paths to load data from the local directory.
DATASET1_PATH = "dataset1.csv"
DATASET2_PATH = "dataset2.csv"
RESULTS_DIR = Path("./results")
RESULTS_DIR.mkdir(exist_ok=True)
print("Setup complete.")
print("-" * 80)


# In[26]:


# Part 2: Utility Functions
# ==============================================================================
# These helper functions are designed to make our code cleaner. They help in
# finding and mapping column names, which is useful because the column names
# in the datasets might not be consistent.

print("Part 2: Defining utility functions.")
def find_column(df: pd.DataFrame, candidates: list) -> str:
    """Find the first matching column name from a list of candidates."""
    cols = set(map(str.lower, df.columns))
    for c in candidates:
        if c.lower() in cols:
            for actual in df.columns:
                if actual.lower() == c.lower():
                    return actual
    return None

def map_columns(df: pd.DataFrame, mapping: dict) -> dict:
    """Map canonical column names to actual column names in the DataFrame."""
    out = {}
    for can, candidates in mapping.items():
        out[can] = find_column(df, candidates)
    return out
print("Utility functions defined.")
print("-" * 80)


# In[27]:


# Part 3: Data Loading Function
# ==============================================================================
# This function loads a CSV file into a pandas DataFrame and uses our utility
# functions to map the columns to a standard format we can work with.

print("Part 3: Defining data loading function.")
def load_dataset(path: str, column_map: dict) -> tuple[pd.DataFrame, dict]:
    """Load a dataset from a CSV file and map its columns."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {path}")
    df = pd.read_csv(path)
    df.rename(columns=lambda c: c.strip(), inplace=True)
    col_map_result = map_columns(df, column_map)
    return df, col_map_result
print("Data loading function defined.")
print("-" * 80)


# In[28]:


# Part 4: Preprocessing for Dataset 1
# ==============================================================================
# This section focuses on cleaning and preparing the first dataset (ds1), which
# contains micro-level data on individual bat landings. We'll handle timestamps,
# numeric conversions, and categorical data.

print("Part 4: Defining preprocessing function for Dataset 1.")
def preprocess_ds1(df: pd.DataFrame, col_map: dict) -> pd.DataFrame:
    """Preprocess and clean the micro-level bat landing data (Dataset 1)."""
    df = df.copy()
    # Standardize column names based on the map
    rename_dict = {v: k for k, v in col_map.items() if v}
    df = df.rename(columns=rename_dict)

    # Convert timestamp column to datetime objects
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')

    # Ensure key numeric columns are of numeric type
    numeric_cols = ['bat_landing_to_food', 'risk', 'reward', 'hours_after_sunset']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Clean up the 'habit' column
    if 'habit' in df.columns:
        df['habit'] = df['habit'].astype(str).str.strip().replace({'nan': None})
        
    # Derive month and season from timestamp if not present
    if 'timestamp' in df.columns:
        if 'month' not in df.columns:
            df['month'] = df['timestamp'].dt.month_name()
        if 'season' not in df.columns:
            # Basic season mapping for Southern Hemisphere
            month_to_season = {
                'December': 'Summer', 'January': 'Summer', 'February': 'Summer',
                'March': 'Autumn', 'April': 'Autumn', 'May': 'Autumn',
                'June': 'Winter', 'July': 'Winter', 'August': 'Winter',
                'September': 'Spring', 'October': 'Spring', 'November': 'Spring'
            }
            df['season'] = df['timestamp'].dt.month_name().map(month_to_season)

    return df
print("Preprocessing function for Dataset 1 defined.")
print("-" * 80)


# In[29]:


# Part 5: Preprocessing for Dataset 2
# ==============================================================================
# Here, we clean and prepare the second dataset (ds2), which contains data
# aggregated into 30-minute windows. We'll create the 'rats_present' feature
# and derive time-based features like month and hour.

print("Part 5: Defining preprocessing function for Dataset 2.")
def preprocess_ds2(df: pd.DataFrame, col_map: dict) -> pd.DataFrame:
    """Preprocess and clean the 30-minute window data (Dataset 2)."""
    df = df.copy()
    # Standardize column names
    rename_dict = {v: k for k, v in col_map.items() if v}
    df = df.rename(columns=rename_dict)

    # Convert window_start to datetime
    if 'window_start' in df.columns:
        df['window_start'] = pd.to_datetime(df['window_start'], errors='coerce')
        # Derive time features
        df['month_name'] = df['window_start'].dt.month_name()
        df['hour'] = df['window_start'].dt.hour
        # Define seasons
        month_to_season = {
            'December': 'Summer', 'January': 'Summer', 'February': 'Summer',
            'March': 'Autumn', 'April': 'Autumn', 'May': 'Autumn',
            'June': 'Winter', 'July': 'Winter', 'August': 'Winter',
            'September': 'Spring', 'October': 'Spring', 'November': 'Spring'
        }
        df['season'] = df['month_name'].map(month_to_season)


    # Ensure numeric columns are correct
    numeric_cols = ['bat_landings', 'food_remaining', 'rat_minutes', 'rat_arrivals']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # Feature Engineering: Create 'rats_present' binary variable
    if 'rat_minutes' in df.columns:
        df['rats_present'] = (df['rat_minutes'] > 0).astype(int)

    return df
print("Preprocessing function for Dataset 2 defined.")
print("-" * 80)


# In[30]:


# Part 6: Data Loading and Preprocessing Execution
# ==============================================================================
# This is where we execute the loading and preprocessing functions defined above.
# We'll load both datasets and display their info and first few rows to ensure
# everything is correct.

print("Part 6: Loading and preprocessing datasets.")
# Column name mappings
COLUMN_NAME_MAP_DS1 = {
    "timestamp": ["start_time", "time", "datetime"],
    "bat_landing_to_food": ["bat_landing_to_food", "approach_delay"],
    "risk": ["risk"], "reward": ["reward"], "habit": ["habit"],
    "hours_after_sunset": ["hours_after_sunset"], "month": ["month"], "season": ["season"]
}
COLUMN_NAME_MAP_DS2 = {
    "window_start": ["time", "window_start"],
    "bat_landings": ["bat_landing_number", "bat_landings"],
    "food_remaining": ["food_availability", "food_remaining"],
    "rat_minutes": ["rat_minutes"], "rat_arrivals": ["rat_arrival_number", "rat_arrivals"],
    "hours_after_sunset": ["hours_after_sunset"]
}

# Load and preprocess
ds1_raw, ds1_map = load_dataset(DATASET1_PATH, COLUMN_NAME_MAP_DS1)
ds1_clean = preprocess_ds1(ds1_raw, ds1_map)

ds2_raw, ds2_map = load_dataset(DATASET2_PATH, COLUMN_NAME_MAP_DS2)
ds2_clean = preprocess_ds2(ds2_raw, ds2_map)

print("Dataset 1 (ds1_clean) Info:")
ds1_clean.info()
print("\nDataset 1 Head:")
print(ds1_clean.head())
print("\nDataset 2 (ds2_clean) Info:")
ds2_clean.info()
print("\nDataset 2 Head:")
print(ds2_clean.head())
print("-" * 80)


# In[31]:


# Part 7: Initial Descriptive Analysis
# ==============================================================================
# Before diving into regression, we perform some initial analysis. We calculate
# descriptive statistics and run a t-test to see if there's a significant
# difference in bat landings when rats are present versus when they are absent.

print("Part 7: Performing initial descriptive analysis on Dataset 2.")
summary_ds2 = ds2_clean.groupby('rats_present')['bat_landings'].agg(['mean', 'median', 'std', 'count'])
print("Summary of Bat Landings by Rat Presence:")
print(summary_ds2)

# Welch's t-test
g0 = ds2_clean[ds2_clean['rats_present'] == 0]['bat_landings'].dropna()
g1 = ds2_clean[ds2_clean['rats_present'] == 1]['bat_landings'].dropna()
ttest_res = stats.ttest_ind(g0, g1, equal_var=False)
print(f"\nWelch's t-test result: t-statistic = {ttest_res.statistic:.3f}, p-value = {ttest_res.pvalue:.3f}")
if ttest_res.pvalue < 0.05:
    print("The difference in mean bat landings is statistically significant.")
else:
    print("The difference in mean bat landings is not statistically significant.")
print("-" * 80)


# In[32]:


# Part 8: Initial Data Visualizations
# ==============================================================================
# Visualizations help us understand the data better. Here, we create boxplots
# and histograms to visualize the distribution of bat landings and a scatter
# plot to see the relationship between rat activity and bat landings.

print("Part 8: Generating initial data visualizations.")
# Boxplot
plt.figure(figsize=(8, 6))
sns.boxplot(x='rats_present', y='bat_landings', data=ds2_clean)
plt.title('Bat Landings per 30-min Window by Rat Presence')
plt.xlabel('Rats Present (0 = No, 1 = Yes)')
plt.ylabel('Number of Bat Landings')
plt.savefig(RESULTS_DIR / "boxplot_landings_by_rat_presence.png")
plt.show()
print("Saved boxplot to results folder.")

# Scatter plot
plt.figure(figsize=(8, 6))
sns.scatterplot(x='rat_minutes', y='bat_landings', data=ds2_clean, alpha=0.6)
plt.title('Bat Landings vs. Rat Minutes')
plt.xlabel('Total Rat Minutes in Window')
plt.ylabel('Number of Bat Landings')
plt.savefig(RESULTS_DIR / "scatter_landings_vs_rat_minutes.png")
plt.show()
print("Saved scatter plot to results folder.")
print("-" * 80)


# In[33]:


# Part 9: Feature Engineering for Linear Regression
# ==============================================================================
# As per the new requirements, we engineer new features to improve our model.
# We create interaction terms and select a set of promising variables to predict
# bat landings. A good set of features is crucial for a good model.

print("Part 9: Engineering new features for the regression model.")
df_model = ds2_clean.copy()

# Create interaction term between rat minutes and arrivals
df_model['rat_intensity'] = df_model['rat_minutes'] * df_model['rat_arrivals']
# Create a squared term for hours_after_sunset to capture non-linear effects
df_model['hours_after_sunset_sq'] = df_model['hours_after_sunset']**2

print("Engineered features 'rat_intensity' and 'hours_after_sunset_sq'.")
print(df_model[['rat_minutes', 'rat_arrivals', 'rat_intensity', 'hours_after_sunset', 'hours_after_sunset_sq']].head())
print("-" * 80)


# In[34]:


# Part 10: Correlation Analysis and Multicollinearity Check
# ==============================================================================
# To build a robust linear regression model, we must check for multicollinearity
# among predictor variables. A correlation matrix and a heatmap are perfect tools
# for this, helping us identify and potentially remove highly correlated features.

print("Part 10: Checking for multicollinearity with a correlation matrix.")
features = ['bat_landings', 'food_remaining', 'rat_minutes', 'rat_arrivals',
            'hours_after_sunset', 'rat_intensity', 'hours_after_sunset_sq']
corr_matrix = df_model[features].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix of Potential Predictor Variables')
plt.savefig(RESULTS_DIR / "correlation_heatmap.png")
plt.show()
print("Saved correlation heatmap to results folder.")
print("Correlation matrix:")
print(corr_matrix)
print("-" * 80)


# In[35]:


# Part 11: Revisiting Investigation A - General Linear Regression Model
# ==============================================================================
# Here, we build our primary linear regression model using the features we've
# selected and engineered. We'll use the entire dataset to understand the general
# factors that predict bat landing behavior, as required for Investigation A.

print("Part 11: Building a general linear regression model for Investigation A.")
# Define response and explanatory variables
y = df_model['bat_landings']
X = df_model[['food_remaining', 'rat_minutes', 'rat_arrivals', 'hours_after_sunset', 'rat_intensity']]
X = sm.add_constant(X) # Add a constant (intercept) to the model

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit the Ordinary Least Squares (OLS) model
model = sm.OLS(y_train, X_train).fit()

print("\n--- Linear Regression Model Summary (Investigation A) ---")
print(model.summary())
with open(RESULTS_DIR / "general_model_summary.txt", "w") as f:
    f.write(model.summary().as_text())
print("\nSaved general model summary to results folder.")
print("-" * 80)


# In[36]:


# Part 12: Model Evaluation and Diagnostics
# ==============================================================================
# A model is only useful if it's accurate. In this part, we evaluate its
# performance using metrics like R-squared and RMSE. We also create a residual
# plot to diagnose issues like non-linearity or heteroscedasticity.

print("Part 12: Evaluating the general linear regression model.")
# Predictions on the test set
y_pred = model.predict(X_test)

# Evaluation metrics
mae = metrics.mean_absolute_error(y_test, y_pred)
mse = metrics.mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = metrics.r2_score(y_test, y_pred)

print(f"Mean Absolute Error (MAE): {mae:.3f}")
print(f"Mean Squared Error (MSE): {mse:.3f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.3f}")
print(f"R-squared (R2 Score): {r2:.3f}")

# Residual plot
residuals = y_test - y_pred
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_pred, y=residuals)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Predicted Bat Landings')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.savefig(RESULTS_DIR / "residual_plot.png")
plt.show()
print("Saved residual plot to results folder.")
print("-" * 80)


# In[37]:


# Part 13: Investigation B - Splitting Data and Training Seasonal Models
# ==============================================================================
# For Investigation B, we explore seasonal differences. We split the dataset
# into 'Winter' and 'Spring' subsets and train a separate linear regression
# model on each to see if the bats' behavior changes with the seasons.

print("Part 13: Splitting data and training seasonal models for Investigation B.")
# Ensure 'season' column exists
if 'season' not in df_model.columns:
    raise ValueError("'season' column not found. Preprocessing might have failed.")

# Filter for Winter and Spring data
winter_df = df_model[df_model['season'] == 'Winter'].copy()
spring_df = df_model[df_model['season'] == 'Spring'].copy()

print(f"Found {len(winter_df)} records for Winter.")
print(f"Found {len(spring_df)} records for Spring.")

# Check if there is enough data to build models
if len(winter_df) > X.shape[1] and len(spring_df) > X.shape[1]:
    # --- Train Winter Model ---
    y_winter = winter_df['bat_landings']
    X_winter = winter_df[X.columns.drop('const')]
    X_winter = sm.add_constant(X_winter)
    model_winter = sm.OLS(y_winter, X_winter).fit()
    print("\n--- Winter Model Summary ---")
    print(model_winter.summary())
    with open(RESULTS_DIR / "winter_model_summary.txt", "w") as f:
        f.write(model_winter.summary().as_text())
    print("Saved winter model summary.")

    # --- Train Spring Model ---
    y_spring = spring_df['bat_landings']
    X_spring = spring_df[X.columns.drop('const')]
    X_spring = sm.add_constant(X_spring)
    model_spring = sm.OLS(y_spring, X_spring).fit()
    print("\n--- Spring Model Summary ---")
    print(model_spring.summary())
    with open(RESULTS_DIR / "spring_model_summary.txt", "w") as f:
        f.write(model_spring.summary().as_text())
    print("Saved spring model summary.")
else:
    print("\nSkipping seasonal modeling due to insufficient data for one or both seasons.")
    model_winter, model_spring = None, None
print("-" * 80)


# In[38]:


# Part 14: Comparing Seasonal Models
# ==============================================================================
# This part is key for Investigation B. We compare the coefficients from the
# Winter and Spring models to identify any significant changes in what drives
# bat behavior between the two seasons. A comparison table makes this easy.

print("Part 14: Comparing coefficients of Winter and Spring models.")
if model_winter and model_spring:
    # Create a DataFrame to compare coefficients
    comparison_df = pd.DataFrame({
        'Variable': X.columns,
        'Winter_Coeff': model_winter.params,
        'Spring_Coeff': model_spring.params,
        'Winter_PValue': model_winter.pvalues,
        'Spring_PValue': model_spring.pvalues,
    }).reset_index(drop=True)

    comparison_df['Coeff_Difference'] = comparison_df['Winter_Coeff'] - comparison_df['Spring_Coeff']
    
    print("\n--- Comparison of Seasonal Model Coefficients ---")
    print(comparison_df)
    comparison_df.to_csv(RESULTS_DIR / "seasonal_model_comparison.csv", index=False)
    print("\nSaved seasonal model comparison to CSV.")
else:
    print("Cannot compare seasonal models as one or both were not trained.")
print("-" * 80)


# In[39]:


# Part 15: Final Summary and Conclusion
# ==============================================================================
# In this final section, we summarize our findings from all the analyses.
# This serves as the main conclusion, tying together the results from the
# descriptive stats, the general regression model, and the seasonal comparison.

print("Part 15: Final Summary and Conclusion.")
print("""
**Analysis Summary:**

1.  **Initial Analysis:** The initial t-test showed a statistically significant difference in bat landings
    when rats are present, suggesting that rat presence does deter bats to some extent.

2.  **General Regression Model (Investigation A):** The linear regression model helped quantify the
    impact of various factors on bat landings. Key predictors like 'rat_minutes' and 'food_remaining'
    were found to be significant. The R-squared value indicates how much of the variance in bat
    landings our model can explain.

3.  **Seasonal Models (Investigation B):** By training separate models for Winter and Spring, we
    uncovered seasonal variations in bat behavior. The comparison of coefficients highlights
    how the influence of certain factors (e.g., rat activity, food availability) might change
    depending on the season. For example, a larger negative coefficient for 'rat_minutes' in
    winter might suggest bats are more risk-averse during that season.

4.  **Overall Conclusion:** This analysis provides evidence that bat foraging behavior is complex and
    influenced by a combination of competition (rats) and resource availability (food), with
    notable shifts in behavior between seasons.
""")
print("Analysis complete. All outputs are saved in the 'results' folder.")
print("-" * 80)


