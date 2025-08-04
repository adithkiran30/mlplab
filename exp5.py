import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
import seaborn as sns

file_path = r"C:\Users\adith\OneDrive\Desktop\MLP LAB\breast-cancer.csv"

df= pd.read_csv(file_path)

y=df['diagnosis']
x=df.drop(['diagnosis'], axis=1)
x=x.drop('id', axis=1)

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=0) 

K = []
training = []
test = []
scores = {}

for k in range(2, 21):
    clf = KNeighborsClassifier(n_neighbors=k)
    clf.fit(X_train, y_train)
    training_score = clf.score(X_train, y_train)
    test_score = clf.score(X_test, y_test)
    K.append(k)

    training.append(training_score)
    test.append(test_score)
    scores[k] = (training_score, test_score)

for keys, values in scores.items():
    print(keys, ":", values)

ax = sns.stripplot(x=K, y=training)
ax.set(xlabel ='Values of k', ylabel='Training Score')
plt.show()

ax = sns.stripplot(x=K, y=test)
ax.set(xlabel ='Values of k', ylabel='Testing Score')
plt.show()

plt.scatter(K, training, color='k')
plt.scatter(K, test, color='g')
plt.show()