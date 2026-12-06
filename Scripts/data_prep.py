import pandas as pd
import numpy as np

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
data_master = data_master.drop(['track_id','musical_key','release_date'], axis=1)

# Create target columns
data_targeted = data_master.copy()
targets = ['Rock','Pop','Dance/Electronic','Hip-Hop','Indie/Alternative','R&B','Latin','K-Pop']
for genre in targets:
    data_targeted['is_' + genre] = (data_master['genre'] == genre).astype(int)

data_targeted = data_targeted.drop(columns=['genre', 'track_title', 'artist_name'])

# Save data set
data_targeted.to_csv('data_targetet.csv')