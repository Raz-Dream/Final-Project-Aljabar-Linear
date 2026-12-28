# Load the dataset
data_path = 'smartphones.csv'
try:
    df = pd.read_csv(data_path, encoding='ascii', delimiter=',')
    print('Data loaded successfully.')
    display(df.head())
except Exception as e:
    print('Error loading data:', e)