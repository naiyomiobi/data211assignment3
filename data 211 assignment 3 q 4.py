import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv("kidney_disease.csv")

#dr/op rows with missing values
df = df.dropna()

#convert all text columns to numeric
df = pd.get_dummies(df, drop_first=True)

classification_column = [col for col in df.columns if "classification" in col][0]

X = df.drop(classification_column, axis=1)
y = df[classification_column]

# traintest split (70% train, 30% test)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

#QUESTION ANSWERS

# In kidney disease prediction, a true positive means the model correctly
# predicts that a patient has kidney disease.
#A true negative means the model correctly predicts that a patient does not have kidney disease.
#A false positive means the model predicts kidney disease when the patient does not actually have it.
#A false negative means the model predicts that a patient is healthy when they actually have kidney disease.

#Accuracy alone may not be enough because the dataset may be imbalanced,
# and the model could appear accurate while still missing many disease cases.
#If missing a kidney disease case is very serious, Recall is the most important metric
# because it measures how many actual kidney disease cases the model correctly identifies.
