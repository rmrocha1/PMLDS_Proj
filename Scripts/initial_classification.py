import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np

# Read data
data_PC_train = pd.read_csv('data_scaled_train.csv')
data_PC_val = pd.read_csv('data_scaled_val.csv')

# Separate target data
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
target = 'is_Latin'

X_PC_train = data_PC_train.drop(columns=columns)
Y_PC_train = data_PC_train[target]
X_PC_val = data_PC_val.drop(columns=columns)
Y_PC_val = data_PC_val[target]

# Create and train model
clf = MLPClassifier(max_iter=2000, hidden_layer_sizes=(100,100,100,2), random_state=1, solver='adam')
clf.fit(X_PC_train, Y_PC_train)

Y_pred_train = clf.predict(X_PC_train)
Y_pred = clf.predict(X_PC_val)

Y_pred_train_proba = clf.predict_proba(X_PC_train)*100
Y_pred_proba = clf.predict_proba(X_PC_val)*100

print(f'Probabilities')
print(Y_pred_proba)

# Calculate accuracy
acc_train = accuracy_score(Y_PC_train, Y_pred_train)
acc_test = accuracy_score(Y_PC_val, Y_pred)

print(f'Accuracy train data\t', acc_train)
print(f'Accuracy test data\t', acc_test)

np.set_printoptions(precision=2)

# Plot non-normalized confusion matrix
titles_options = [
    ("Confusion matrix, without normalization", None),
    ("Normalized confusion matrix", "true"),
]
for title, normalize in titles_options:
    disp = ConfusionMatrixDisplay.from_estimator(
        clf,
        X_PC_val,
        Y_PC_val,
        cmap=plt.cm.Blues,
        normalize=normalize,
    )
    disp.ax_.set_title(title)

    print(title)
    print(disp.confusion_matrix)

plt.show()