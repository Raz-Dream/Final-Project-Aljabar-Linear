# Visualizations for Exploratory Data Analysis

plt.figure(figsize=(12, 6))
sns.histplot(df['price'], kde=True, bins=30)
plt.title('Distribution of Smartphone Prices')
plt.xlabel('Price')
plt.ylabel('Count')
plt.show()

# Count plot for brands (pie chart style using countplot):
plt.figure(figsize=(14, 7))
sns.countplot(data=df, x='brand_name', order=df['brand_name'].value_counts().index)
plt.title('Count of Smartphones by Brand')
plt.xlabel('Brand Name')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.show()

# Pair Plot for a few selected numeric features
sample_numeric_cols = ['price', 'screen_size', 'battery_capacity', 'ram', 'storage']
sns.pairplot(df[sample_numeric_cols].dropna())
plt.suptitle('Pairplot of Selected Numeric Features', y=1.02)
plt.show()