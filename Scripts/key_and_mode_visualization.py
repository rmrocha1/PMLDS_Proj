import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Read data
data = pd.read_csv('data_scaled_train.csv')

# Preprocess data for visualization
noise_magnitude = 0.2
data['key_x'] += np.random.uniform(-noise_magnitude, noise_magnitude, size=data.__len__())
data['key_y'] += np.random.uniform(-noise_magnitude, noise_magnitude, size=data.__len__())

# Plot genre by key and mode
f, a = plt.subplots(2,3)
sns.scatterplot(
    data=data[data['mode'] == 1],
    x='key_x',
    y='key_y',
    hue='is_Hip-Hop',
    size='is_Hip-Hop',
    sizes=(5,15),
    size_norm=(0,1),
    ax=a[0,0])
sns.scatterplot(
    data=data[data['mode'] == 0],
    x='key_x',
    y='key_y',
    hue='is_Hip-Hop',
    size='is_Hip-Hop',
    sizes=(5,15),
    size_norm=(0,1),
    ax=a[1,0])
sns.scatterplot(
    data=data[data['mode'] == 1],
    x='key_x',
    y='key_y',
    hue='is_Rock',
    size='is_Rock',
    sizes=(5,15),
    size_norm=(0,1),
    ax=a[0,1])
sns.scatterplot(
    data=data[data['mode'] == 0],
    x='key_x',
    y='key_y',
    hue='is_Rock',
    size='is_Rock',
    sizes=(5,15),
    size_norm=(0,1),
    ax=a[1,1])
sns.scatterplot(
    data=data[data['mode'] == 1],
    x='key_x',
    y='key_y',
    hue='is_Latin',
    size='is_Latin',
    sizes=(5,15),
    size_norm=(0,1),
    ax=a[0,2])
sns.scatterplot(
    data=data[data['mode'] == 0],
    x='key_x',
    y='key_y',
    hue='is_Latin',
    size='is_Latin',
    sizes=(5,15),
    size_norm=(0,1),
    ax=a[1,2])

a[0,0].set_title('Hip-Hop')
a[0,0].get_xaxis().set_visible(False)
a[0,0].set_ylabel('key_y, major')
a[1,0].set_ylabel('key_y, minor')
a[0,1].set_title('Rock')
a[0,1].get_xaxis().set_visible(False)
a[0,1].get_yaxis().set_visible(False)
a[1,1].get_yaxis().set_visible(False)
a[0,2].set_title('Latin')
a[0,2].get_xaxis().set_visible(False)
a[0,2].get_yaxis().set_visible(False)
a[1,2].get_yaxis().set_visible(False)

plt.show()