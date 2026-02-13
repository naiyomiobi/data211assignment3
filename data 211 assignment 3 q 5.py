import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("kidney_disease.csv")

df = df.dropna()

df = pd.get_dummies(df, drop_first=True)

classification_column = [col for col in df.columns if "classification" in col][0]

X = df.drop(classification_column, axis=1)
y = df[classification_column]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

k_values = [1, 3, 5, 7, 9]
accuracy_results = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    accuracy_results.append(accuracy)


# create table of results
results_table = pd.DataFrame({
    "k Value": k_values,
    "Test Accuracy": accuracy_results
})

print("\nAccuracy Results for Different k Values:")
print(results_table)


#identify best k
best_index = accuracy_results.index(max(accuracy_results))
best_k = k_values[best_index]

print("\nBest k value:", best_k)
print("Highest Test Accuracy:", max(accuracy_results))


#ANSWERS
#Changing k affects how smooth or flexible the model is.

#Small values of k make the model very sensitive to individual data points,
# which can cause overfitting because the model may memorize noise in the training data.

#very large values of k make the model more general and less sensitive to noise,
# but this can cause underfitting because the model may miss important patterns.

#Choosing the right k helps balance between overfitting and underfitting.
