import pandas as pd

files = ['audio_features.csv','chart_longevity_panel.csv','track_metadata.csv']

for file in files:
    data = pd.read_csv(file)
    print(f'\n',file,f'\n')
    print(data.info())
    print(data.describe())

metadata = pd.read_csv('track_metadata.csv')
genres = ['Rock','Pop','Dance/Electronic','Hip-Hop','Indie/Alternative','R&B','Latin','K-Pop']
for genre in genres:
    count = (metadata['genre'] == genre).sum()
    print(genre, count)