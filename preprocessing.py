import pandas as pd
import numpy as np

# ===============================
# 1. LOAD DATASET
# ===============================
df = pd.read_csv("weatherAUS_rainfall_prediction_dataset_cleaned (1).csv")
print("Original Shape:", df.shape)

# ===============================
# 2. DATE FEATURE EXTRACTION
# ===============================
df['Date'] = pd.to_datetime(df['Date'])
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year
df = df.drop('Date', axis=1)

# ===============================
# 3. DROP UNNECESSARY COLUMNS
# ===============================
df = df.drop(['Location'], axis=1)

# ===============================
# 4. HANDLE MISSING VALUES
# ===============================
df = df.dropna(subset=['Rainfall'])

# Numerical → mean
num_cols = df.select_dtypes(include=['float64', 'int64']).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].mean())

# Categorical → mode
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# ===============================
# 5. CONVERT YES/NO TO 0/1
# ===============================
df['RainToday'] = df['RainToday'].map({'No': 0, 'Yes': 1})
df['RainTomorrow'] = df['RainTomorrow'].map({'No': 0, 'Yes': 1})

# ===============================
# 6. OUTLIER REMOVAL (IQR METHOD)
# ===============================
Q1 = df['Rainfall'].quantile(0.25)
Q3 = df['Rainfall'].quantile(0.75)
IQR = Q3 - Q1

df = df[(df['Rainfall'] >= Q1 - 1.5*IQR) & (df['Rainfall'] <= Q3 + 1.5*IQR)]

# ===============================
# 7. FEATURE ENGINEERING
# ===============================
df['TempDiff'] = df['MaxTemp'] - df['MinTemp']
df['HumidityDiff'] = df['Humidity3pm'] - df['Humidity9am']

# ===============================
# 8. RAINFALL CLASSIFICATION (TARGET)
# ===============================
def classify_rainfall(rain):
    if rain == 0:
        return 0      # Less Rainy
    elif rain <= 5:
        return 1      # Rainy
    else:
        return 2      # Very Rainy

df['RainClass'] = df['Rainfall'].apply(classify_rainfall)

# ===============================
# 9. ENCODE CATEGORICAL VARIABLES
# ===============================
df = pd.get_dummies(df, drop_first=True)

# ===============================
# 10. REMOVE ANY REMAINING NULLS
# ===============================
df = df.dropna()

# ===============================
# 11. FEATURE SELECTION (REMOVE LOW CORRELATION)
# ===============================
corr = df.corr()['RainClass'].abs()
low_corr_features = corr[corr < 0.01].index
df = df.drop(low_corr_features, axis=1)

# ===============================
# 12. SPLIT FEATURES & TARGET
# ===============================
X = df.drop('RainClass', axis=1)
y = df['RainClass']

# Save column names
feature_names = X.columns

# ===============================
# 13. FEATURE SCALING (KEEP NAMES)
# ===============================
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_names)

# ===============================
# 14. HANDLE IMBALANCED DATA (SMOTE)
# ===============================
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_final, y_final = smote.fit_resample(X_scaled, y)

# ===============================
# 15. FINAL DATASET CREATION (WITH COLUMN NAMES)
# ===============================
final_df = pd.DataFrame(X_final, columns=feature_names)
final_df['RainClass'] = y_final

print("Final Shape:", final_df.shape)
print("\nClass Distribution After SMOTE:")
print(final_df['RainClass'].value_counts())

# ===============================
# 16. SAVE CLEAN DATASET
# ===============================
final_df.to_csv("final_processed_rainfall_data.csv", index=False)

print("\n✅ DONE! File saved as: final_processed_rainfall_data.csv")