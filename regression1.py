import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

student = pd.DataFrame({
    "Study_Hours": [2, 3, 4, 5, 1, 6, 7, 3, 8, 5],
    "Marks": [45, 50, 55, 65, 40, 70, 85, 52, 90, 68]
})

x = student["Study_Hours"]
y = student["Marks"]

dx = x - x.mean()
dy = y - y.mean()

s11 = (dx**2).sum()
s12 = (dx*dy).sum()

b1 = s12/(s11**2)
a = y.mean() - (b1*x.mean())
ypred = a + b1*x

print("a = ", a)
print("b1 = ", b1)
print("Predicted Marks", ypred)
