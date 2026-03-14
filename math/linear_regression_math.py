import matplotlib.pyplot as plt

"""
Python Script used to understand how linear regression models works from inside out.
This is what libraries do for us, saving a lot of manual work we should at least understand.
"""

# Study hours
x = [1, 2, 3, 4, 5, 6, 7, 8]
# GPA
y = [2.5, 3, 3.5, 3.7, 4, 4.1, 4.4, 5]

# Get the ecuation parameters (y = mx + b)
# Using (1, 2.5), (8, 5)
slope = (5 - 2.5) / (8 - 1)

# Chart settings
plt.figure(figsize=(12, 8))
plt.title("Data Distribution")
# Plot the raw data points
plt.scatter(x, y)

# Predict 7.5 study hours GPA
predicted = (slope * 7.5) - (slope) + 2.5
# Feedback
print(f"A student with 7.5 study hours would have a GPA of {predicted:.2f}")
# Plot the relationship line of the data points
plt.scatter(x=7.5, y=predicted, c="r")
plt.plot(x, [((2.5 / 7) * v) - (2.5/7) + 2.5 for v in x], color="red")
# Show the plot on screen
plt.show()