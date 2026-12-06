import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Read data
data_latin = pd.read_csv('data_latin.csv')
data_kpop = pd.read_csv('data_kpop.csv')

# Make plots
columns = ['danceability','energy','valence','tempo_bpm']

g = sns.PairGrid(data_kpop, x_vars=columns, y_vars=columns, hue='is_kpop')
g.map_diag(
    sns.kdeplot,
    fill=True,
    common_norm=False
    )
g.map_lower(
    sns.scatterplot,
    size=data_kpop['is_kpop'],
    sizes=(5,30),
    size_norm=(0,1)
    )
g.map_upper(sns.kdeplot)
g.add_legend()

plt.show()