import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load Data
df = pd.read_csv('../data/raw/heart.csv')

#Checking for Missing & Duplicates values
print("Missing Values:\n", df.isnull().sum())
print("Duplicates:", df.duplicated().sum())

# Drop duplicates for the clean version
df = df.drop_duplicates()

# --- VISUALIZATIONS ---

# 1. Target Distribution (Bar Chart)
plt.figure(figsize=(6,4))
sns.countplot(x='target', data=df)
plt.title('Heart Disease Distribution (0=No, 1=Yes)')
plt.savefig('../data/processed/1_target_dist.png')

# 2. Correlation Matrix (Heatmap) - MANDATORY for insights
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, fmt='.1f', cmap='coolwarm')
plt.title('Correlation Matrix')
plt.savefig('../data/processed/2_correlation.png')

# 3. Age Distribution (Histogram)
plt.figure(figsize=(6,4))
sns.histplot(df['age'], kde=True, bins=20)
plt.title('Age Distribution')
plt.savefig('../data/processed/3_age_dist.png')

# 4. Chest Pain vs Target (Box Plot)
plt.figure(figsize=(6,4))
sns.boxplot(x='target', y='age', data=df)
plt.title('Age vs Heart Disease')
plt.savefig('../data/processed/4_age_target_box.png')

# 5. Save Cleaned Data
df.to_csv('../data/processed/heart_clean.csv', index=False)
print("EDA Complete. Images saved to data/processed/")