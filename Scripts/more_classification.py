import pandas as pd
from sklearn.neural_network import MLPClassifier
#from sklearn.model_selection import cross_val_score
#from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay
import matplotlib.pyplot as plt

# Read data
data_scaled_train = pd.read_csv('data_scaled_train.csv')
data_scaled_val = pd.read_csv('data_scaled_val.csv')
data_scaled_test = pd.read_csv('data_scaled_test.csv')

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

X_scaled_train = data_scaled_train.drop(columns=columns)
Y_scaled_train = data_scaled_train[target]
X_scaled_val = data_scaled_val.drop(columns=columns)
Y_scaled_val = data_scaled_val[target]
X_scaled_test = data_scaled_test.drop(columns=columns)
Y_scaled_test = data_scaled_test[target]

X_scaled = pd.concat([X_scaled_train, X_scaled_val], ignore_index=True)
Y_scaled = pd.concat([Y_scaled_train, Y_scaled_val], ignore_index=True)

# Create and train model
clf = MLPClassifier(max_iter=2000, random_state=1, hidden_layer_sizes=(200,100,50), solver='lbfgs')
clf.fit(X_scaled, Y_scaled)
#scores = cross_val_score(clf, X_scaled, Y_scaled, cv=5, scoring='recall')
#parameters = {
#    'solver' : ('adam', 'lbfgs', 'sgd'),
#    'hidden_layer_sizes' : [(50, 100, 50), (100, 200, 100), (200, 400, 200)]
#}
#grid_search = GridSearchCV(clf, parameters, cv=5, scoring='precision')
#grid_search.fit(X_scaled, Y_scaled)

# Check scores
#print(grid_search.best_params_)
#print(grid_search.best_score_)

# Make predictions
Y_pred = clf.predict(X_scaled_test)

# Check confusion matrix
cm = confusion_matrix(Y_scaled_test, Y_pred)
display = ConfusionMatrixDisplay(cm).plot(cmap=plt.cm.Blues)
plt.show()

# Plot ROC
display = RocCurveDisplay.from_estimator(clf, X_scaled_test, Y_scaled_test)

plt.show()