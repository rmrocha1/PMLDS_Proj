import pandas as pd
from sklearn.cluster import KMeans

# Read data
data_train = pd.read_csv('data_scaled_train.csv')
data_val = pd.read_csv('data_scaled_val.csv')

# Separate data
columns = [
        'song_id',
        'is_Rock',
        'is_Pop',
        'is_Dance/Electronic',
        'is_Hip-Hop',
        'is_Indie/Alternative',
        'is_R&B',
        'is_Latin',
        'is_K-Pop'
        ]
# target = 'is_Pop'

X_train = data_train.drop(columns=columns)
Y_train = data_train[columns]
X_val = data_val.drop(columns=columns)
Y_val = data_val[columns]

# Define a classifer
n = 10
kmeans = KMeans(n_clusters=n, random_state=1).fit(X_train)

# Assign clusters to samples
clusters_train = kmeans.predict(X_train)
Y_train_clustered = Y_train.copy()
Y_train_clustered['cluster'] = clusters_train
associated_genre = None

# Create cluster class
class Cluster:
    genres = [
        'Rock',
        'Pop',
        'Dance/Electronic',
        'Hip-Hop',
        'Indie/Alternative',
        'R&B',
        'Latin',
        'K-Pop'
        ]
    instances = {}
    def __init__(self, cluster_id):
        self.id = cluster_id

    def count_instances(self, data):
        min_concentration = 0
        for genre in self.genres:
            column = 'is_' + genre
            total_instances = (data[column] == 1).sum()
            self.instances[genre] = ((data[column] == 1) & (data['cluster'] == self.id)).sum()/total_instances*100
            print(genre, f': ', self.instances[genre])
            if self.instances[genre] >= min_concentration:
                min_concentration = self.instances[genre]
                self.associated_genre = genre


# Count instances across all clusters
clusters = [None] * n

for cluster in range(n):
    clusters[cluster] = Cluster(cluster)
    print(f'\nCluster', cluster, f':')
    clusters[cluster].count_instances(Y_train_clustered)
    print(f'Associated genre:', clusters[cluster].associated_genre)
