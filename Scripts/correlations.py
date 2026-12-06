import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data_latin = pd.read_csv('data_latin.csv')
data_kpop = pd.read_csv('data_kpop.csv')

corr_latin = data_latin.corr()*100
corr_kpop = data_kpop.corr()*100

f, a = plt.subplots(1,2)
sns.heatmap(corr_latin, annot=True, cmap='vanimo', vmin=-100, fmt='.0f', ax=a[0])
sns.heatmap(corr_kpop, annot=True, cmap='vanimo', vmin=-100, fmt='.0f', ax=a[1])

a[0].set_title('Latin')
a[1].set_title('K-Pop')

plt.show()