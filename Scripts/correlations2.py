import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv('data_targeted.csv')

data_train, daata_test = train_test_split(data, random_state=42, test_size=0.2)

corr = data_train.corr()*100

f = plt.figure()

sns.heatmap(corr, annot=True, cmap='vanimo', vmin=-100, fmt='.0f',)

f.suptitle('Correlation heatmap')

plt.show()