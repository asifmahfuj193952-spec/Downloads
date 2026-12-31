from scipy.stats import bernoulli
import numpy as np
import matplotlib.pyplot as plt

p = 0.7
dist = bernoulli(p)

print("p(x=0) =", dist.pmf(0))
print("p(x=1) =", dist.pmf(1))

print("p(x=0) =", dist.cdf(0))
print("p(x=1) =", dist.cdf(1))

print("mean =", dist.mean())
print("variance = ", dist.var())

x = [0,1]
probability = dist.pmf(x)

plt.bar(x, probability)
plt.xticks(x)
plt.title("Bernoulli Distribution PMF")
plt.xlabel("x")
plt.ylabel("probability")
plt.show()


