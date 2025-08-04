from sklearn.model_selection import train_test_split    
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

x = [[1, 2], [2, 3], [3, 4], [5, 6], [7, 8], [8, 9]]

y= [0, 0, 0, 1, 1, 1]

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42)

gnb = GaussianNB()
gnb.fit(X_train, y_train)

y_pred = gnb.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Predicted labels:", y_pred)
print("True labels:", y_test)

