import pandas as pd

#loading the CSV file into a dataframe
df = pd.read_csv("crime1.csv")

#focus on the ViolentCrimesPerPop column
violent_crimes = df["ViolentCrimesPerPop"]

#computing the statistical measures
mean_value = violent_crimes.mean()
median_value = violent_crimes.median()
std_dev = violent_crimes.std()
min_value = violent_crimes.min()
max_value = violent_crimes.max()

print("Mean:", mean_value)
print("Median:", median_value)
print("Standard Deviation:", std_dev)
print("Minimum Value:", min_value)
print("Maximum Value:", max_value)


#QUESTION ANSWERS

#1. Compare mean and median:
# The mean (0.441) is greater than the median(0.39), so the distribution is likely right skewed(positively skewed).

#2. Extreme values:
# The mean is more affected by extreme values because it includes all data points.
# The median is less affected since it only depends on the middle value.
