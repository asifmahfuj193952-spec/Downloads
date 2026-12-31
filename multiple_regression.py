import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

student = pd.DataFrame({
    "Study_Hours":[2,3,4,5,1,6,7,3,8,5],
    "Sleep_Hours":[8,7,6,7,9,6,5,8,6,7],
    "Marks":[45,50,55,65,40,70,85,52,90,68]
})

x1 = student["Study_Hours"]
x2 = student["Sleep_Hours"]
y = student["Marks"]

dx1 = x1 - x1.mean()
dx2 = x2 - x2.mean()
dy = y - y.mean()

s11 = (dx1**2).sum()
s22 = (dx2**2).sum()
s12 = (dx1*dx2).sum()
s1y = (dx1*dy).sum()
s2y = (dx2*dy).sum()

denominator = (s11*s22) - (s12**2)

b1 = ((s1y*s22) - (s2y*s12))/denominator
b2 = ((s2y*s11) - (s1y*s12))/denominator
a = y.mean() - (b1*x1.mean()) - (b2*x2.mean())

ypred = a + (b1*x1) + (b2 * x2)

print(a)
print(b1)
print(b2)

print(ypred)

residual = []

for i in range(len(y)):
    e = y[i] - ypred[i]
    residual.append(e)
SSE = sum(np.array(residual)**2)


SST = sum(np.array([y[i] - y.mean() for i in range(len(y))])**2)
R2 = 1 - (SSE/SST)

print("R2:", R2)

X = np.column_stack((np.ones(len(y)) ,x1, x2 ))
beta = np.linalg.lstsq(X, y, rcond = None)[0]

a, b1, b2 = beta

print("a = ", a)
print("b1 = ", b1)
print("b2 = ", b2)

y_pred = a + (b1*x1) + (b2*x2)

print("Predicted Marks", y_pred)

x1_grid, x2_grid = np.meshgrid(
    np.linspace(x1.min(), x1.max(), 10),
    np.linspace(x2.min(), x2.max(), 10)
)

y_grid = a + (b1*x1_grid) + (b2*x2_grid)


fig = plt.figure(figsize = (10, 7))
ax = fig.add_subplot(111, projection = '3d')

ax.scatter(x1,x2,y, color = "green", label = "Actual Data")
ax.scatter(x1_grid,x2_grid, y_grid, color = "red", label = "Predicted Data")

ax.set_xlabel("Study Hours")
ax.set_ylabel("Sleep Hours")
ax.set_zlabel("Marks")

ax.legend()
plt.show()



