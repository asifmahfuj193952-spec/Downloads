import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
student = pd.DataFrame({
    "Study_Hours": [2, 3, 4, 5, 1, 6, 7, 3, 8, 5],
    "Marks": [45, 50, 55, 65, 40, 70, 85, 52, 90, 68]
})

print(student)

print(student["Study_Hours"].mean())
print(student["Marks"].mean())

print(student["Study_Hours"].var())
print(student["Study_Hours"].std())

print(student["Marks"].describe())

r = student["Study_Hours"].corr(student["Marks"])

print(r)

x = student["Study_Hours"]
y = student["Marks"]

b, a = np.polyfit(x,y,1)

y_pred = a + b*x

print(a,b)
print(y_pred)



