# Select features for prediction (excluding target and non-numeric columns that are not clearly ordinal)
# We'll drop columns like 'id', 'brand_name', 'model', etc. and use other numeric features
features = ['screen_size', 'battery_capacity', 'ram', 'storage', 'camera_mp', 'front_camera_mp', 'refresh_rate', 'weight', 'thickness', 'fast_charging', 'bluetooth_version']

# Check if all selected features are present in the dataframe
existing_features = [feat for feat in features if feat in df.columns]

X = df[existing_features]
y = df['price']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Instantiate and fit the RandomForestRegressor
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Predict on the test set
y_pred = rf.predict(X_test)

# Evaluate the predictions
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f'Mean Squared Error: {mse:.2f}')
print(f'R2 Score: {r2:.2f}')

# Permutation Importance
perm_importance = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=42)
feature_importances = pd.Series(perm_importance.importances_mean, index=existing_features).sort_values(ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(feature_importances.index, feature_importances.values, color='skyblue')
plt.xlabel('Permutation Importance')
plt.title('Feature Importance for Smartphone Price Prediction')
plt.show()