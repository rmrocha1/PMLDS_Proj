import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import seaborn as sns
import matplotlib.pyplot as plt

# Read data
data = pd.read_csv('data_scaled_train.csv')

# Make plots
columns = ['tempo_bpm','energy','valence','liveness']
target = 'is_Hip-Hop'

g = sns.PairGrid(data, x_vars=columns, y_vars=columns, hue=target)
g.map_diag(
    sns.kdeplot,
    fill=True,
    common_norm=False
    )
g.map_lower(
    sns.scatterplot,
    size=data[target],
    sizes=(5,15),
    size_norm=(0,1)
    )
g.map_upper(sns.kdeplot)
g.add_legend()

plt.show()