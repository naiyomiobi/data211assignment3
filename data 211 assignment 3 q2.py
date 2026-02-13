import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv("crime1.csv")

violent_crimes = df["ViolentCrimesPerPop"]

# histogram

plt.figure()
plt.hist(violent_crimes, bins=20)
plt.title("Histogram of Violent Crimes Per Population")
plt.xlabel("Violent Crimes Per Population")
plt.ylabel("Frequency")
plt.show()


# box plot

plt.figure()
plt.boxplot(violent_crimes)
plt.title("Box Plot of Violent Crimes Per Population")
plt.xlabel("Violent Crimes Per Population")
plt.ylabel("Value")
plt.show()


# QUESTION ANSWERS

# The histogram shows that most values are concentrated in the lower to middle range.
# There are fewer observations at the higher end, which suggests the data is right skewed.
# This means a small number of communities have higher violent crime rates compared to most.
# The box plot shows the median around 0.39, which matches the calculated median.
# The spread of the box indicates moderate variability in the middle 50% of the data.
# Points beyond the whiskers suggest possible outliers, meaning some areas have unusually high crime rates.
