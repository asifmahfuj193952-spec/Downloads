import numpy as np

A = np.array([40,50,45])
B = np.array([60,65,70])
C = np.array([70,80,75])

data = np.concatenate((A,B,C))
print(data)
overall_mean = data.mean()

SST = 0
for i in range(len(data)):
    SST += (data[i] - overall_mean)**2

print("SST:", SST)

SSB = 0
groups = [A,B,C]
print(groups)
for group in groups:
    SSB += len(group) * (group.mean() - overall_mean)**2

print("SSB:", SSB)

eta_squared = SSB/SST
eta = np.sqrt(eta_squared)
print("eta squared:", eta_squared)
print("eta:", eta)
