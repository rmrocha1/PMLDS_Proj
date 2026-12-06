import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import seaborn as sns
import matplotlib.pyplot as plt

# Read data
audio_features = pd.read_csv('audio_features.csv')
chart_longevity = pd.read_csv('chart_longevity_panel.csv')
track_metadata = pd.read_csv('track_metadata.csv')

# Combine data sets
data_master = pd.merge(track_metadata, audio_features, on='track_id')
# data_master = pd.merge(data_master, chart_longevity, on='track_id')

# Preprocessing of master data set
data_master['mode'] = (data_master['mode'] == 'Major').astype(int)
key_angles = {'A' : 0,
              'A#' : 30,
              'B' : 60,
              'C' : 90,
              'C#' : 120,
              'D' : 150,
              'D#' : 180,
              'E' : 210,
              'F' : 240,
              'F#' : 270,
              'G' : 300,
              'G#' : 330}
angles = np.deg2rad(data_master['musical_key'].map(key_angles))
data_master['key_x'] = np.cos(angles)
data_master['key_y'] = np.sin(angles)
data_master = data_master.drop(['track_id','musical_key','release_date', 'track_title', 'artist_name'], axis=1)

data_train, data_test = train_test_split(data_master, random_state=42, test_size=0.2)

f, a = plt.subplots(1,2)
features_dict = {
            'acousticness':a[0],
            'liveness':a[1]
            }

#it = 0
for feature, axis in features_dict.items():
#    it = it + 1
    sns.violinplot(data=data_master, x=feature, y='genre', hue='genre', ax=axis)
    if (axis != a[0]):
        axis.get_yaxis().set_visible(False)

f.suptitle('Distribution by Genre - Pt. 4/4')
plt.show()