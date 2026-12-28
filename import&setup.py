# Suppress warnings and set up the notebook
import warnings
warnings.filterwarnings('ignore')

import numpy as np # komputasi numerik (numeric python)
import pandas as pd # manipulasi dan analisis data untuk membentuk tabel (panel data/pyhton data analysis)

import matplotlib # visualisasi grafik
matplotlib.use('Agg')  # Ensuring matplotlib uses the Agg backend (bypass GUI, agar render grafik langsung ke file)
import matplotlib.pyplot as plt #submodul matplot untuk modifikasi grafik
%matplotlib inline

import seaborn as sns # membuat grafik statistik yang lebih baik

# For prediction
from sklearn.model_selection import train_test_split #import fungsi train test split yg akan membagi dataset menjadi training set dan test set
from sklearn.ensemble import RandomForestRegressor #import algo untuk membangun model regresi berbasis kumpulan pohon keputusan
from sklearn.metrics import mean_squared_error, r2_score # Mengimpor metrik evaluasi regresi, yaitu Mean Squared Error (rata-rata kuadrat galat) dan $R^2$ Score (koefisien determinasi).

# For permutation importance
from sklearn.inspection import permutation_importance # komentar penanda

# Set plot style for consistency
sns.set(style='whitegrid') #komentar penanda pengaturan gaya grafik

# Print a statement that the setup is complete
print('Imports and initial setup complete.')