import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
data = pd.read_csv('data_targeted.csv')

X = data.drop(columns=[
        'song_id',
        'is_Rock',
        'is_Pop',
        'is_Dance/Electronic',
        'is_Hip-Hop',
        'is_Indie/Alternative',
        'is_R&B',
        'is_Latin',
        'is_K-Pop'
        ])

Y = data[[
        'song_id',
        'is_Rock',
        'is_Pop',
        'is_Dance/Electronic',
        'is_Hip-Hop',
        'is_Indie/Alternative',
        'is_R&B',
        'is_Latin',
        'is_K-Pop'
        ]]

# Split data
X_pre, X_test, Y_pre, Y_test = train_test_split(X, Y, random_state=42, test_size=0.2)
X_train, X_val, Y_train, Y_val = train_test_split(X_pre, Y_pre, random_state=42, test_size=0.25)

# Preprocessing
X_train_for_scaling = X_train[['tempo_bpm','duration_ms']]
X_val_for_scaling = X_val[['tempo_bpm','duration_ms']]
X_test_for_scaling = X_test[['tempo_bpm','duration_ms']]

MinMax_scaler = MinMaxScaler().set_output(transform='pandas')

X_train_for_scaling = MinMax_scaler.fit_transform(X_train_for_scaling)
X_val_for_scaling = MinMax_scaler.fit_transform(X_val_for_scaling)
X_test_for_scaling = MinMax_scaler.fit_transform(X_test_for_scaling)

X_train[['tempo_bpm','duration_ms']] = X_train_for_scaling
X_val[['tempo_bpm','duration_ms']] = X_val_for_scaling
X_test[['tempo_bpm','duration_ms']] = X_test_for_scaling

targets = ['Rock','Pop','Dance/Electronic','Hip-Hop','Indie/Alternative','R&B','Latin','K-Pop']
for genre in targets:
    X_train['is_' + genre] = Y_train['is_' + genre]
    X_val['is_' + genre] = Y_val['is_' + genre]
    X_test['is_' + genre] = Y_test['is_' + genre]

X_test.to_csv('data_scaled_test.csv')