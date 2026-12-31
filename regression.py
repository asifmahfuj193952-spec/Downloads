import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

student = pd.DataFrame({
    "Study_Hours": [2, 3, 4, 5, 1, 6, 7, 3, 8, 5],
    "Marks": [45, 50, 55, 65, 40, 70, 85, 52, 90, 68]
})

x = student["Study_Hours"]
y = student["Marks"]

r = x.corr(y)
print(r)

b,a = np.polyfit(x,y,1)

y_pred = a + b*x

residual = []
for i in range(len(y)):
    e = y[i] - y_pred[i]
    residual.append(e)
print(a)
print(b)
print(y_pred)
print(residual)
print(sum(residual))

residual = np.array(residual)
SSE = (residual**2).sum()

print("SSE:", SSE)
n = len(y)
MSE = SSE/n
print("MSE:", MSE)
RMSE = np.sqrt(MSE)
print("RMSE:", RMSE)

SST = ((y - y.mean())**2).sum()
R2 = 1 -(SSE/SST)
print("R2:", R2)

plt.scatter(x,y, color = "green", label = "Actual line")
plt.plot(x,y_pred, color = "red", label = "Regression line")

plt.title("actual line with regression line")
plt.xlabel("Study Hours")
plt.ylabel("Predicted Marks")
plt.legend()
plt.show()


X = []
Y = []
t = []
for i in range(len(y)):
    X.append(x.iloc[i] - x.mean())
    Y.append(y.iloc[i] - y.mean())
    t.append(X[i]*Y[i])
b = sum(t)/sum(np.array(x)**2)
a = y.mean() - b*x.mean()
ypred = a + b*x

print(a)
print(b)

print(ypred)

