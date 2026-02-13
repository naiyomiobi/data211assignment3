import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("kidney_disease.csv")

# X with all columns except 'classification'
X = df.drop("classification", axis=1)

# Y with only the 'classification' column
y = df["classification"]

# split the dataset into training (70%) and testing (30%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)


print("Training features shape:", X_train.shape)
print("Testing features shape:", X_test.shape)
print("Training labels shape:", y_train.shape)
print("Testing labels shape:", y_test.shape)


#QUESTION ANSWERS

# We should not train and test a model on the same data because
# the model would simply memorize the data instead of learning patterns.
# This would lead to overfitting, meaning it performs well on known data
# but poorly on new data.

# The purpose of the testing set is to evaluate how well the model
# performs on new data that it has never seen before.
# This helps us measure how accurate and reliable the model is.
