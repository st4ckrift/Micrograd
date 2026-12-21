import math
import matplotlib.pyplot as plt
import numpy as np

# def f(x):
#     return 5*x

# print(f(4))

# xs = np.arange(-5, 5, 1)
# ys = f(xs)
# print(ys)
# plt.plot(xs, ys)
# plt.show()
# h = 0.000000000001
# x = 3.0
# print((f(x+h) - f(x))/h)

h = 0.001

a = 2.0
b = -3.0
c = 10.0
d =  a*b + c
print(d)

d1 = a*b +c
a += h
# do for a, b, c and analyse the derivative of fn d wrt a, b, c. 
d2 = a*b +c

print((d2-d1)/h)


