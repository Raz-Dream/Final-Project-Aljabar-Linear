  # Check for missing values
  missing_values = df.isnull().sum()
  print('Missing values in each column:')
  print(missing_values)

  # If missing values exist, we can choose to drop or fill them. Here, we fill numeric missing values with the median
  numeric_cols = df.select_dtypes(include=[np.number]).columns
  for col in numeric_cols:
      if df[col].isnull().any():
          median_val = df[col].median()
          df[col].fillna(median_val, inplace=True)
          print(f'Filled missing values in {col} with median value: {median_val}')

  # For categorical columns, filling missing values with the mode
  categorical_cols = df.select_dtypes(include=['object']).columns
  for col in categorical_cols:
      if df[col].isnull().any():
          mode_val = df[col].mode()[0]
          df[col].fillna(mode_val, inplace=True)
          print(f'Filled missing values in {col} with mode value: {mode_val}')

  # Verify no missing values remain
  print('Missing values after cleaning:')
  print(df.isnull().sum())

  # If any errors were encountered during these steps, similar notebooks would benefit from ensuring proper handling of missing data using these standard imputation methods.