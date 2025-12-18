import numpy as np
import matplotlib.pyplot as plt

"""
#sigmoid
x = np.linspace(-10, 10, 100)
y = 1 / (1 + np.exp(-x))

plt.plot(x, y)
plt.title("Sigmoid")
plt.grid(True)
plt.show()
"""


"""
#tanh
x = np.linspace(-10, 10, 100)
y = np.tanh(x)

plt.plot(x, y)
plt.title("Tanh")
plt.grid(True)
plt.show()
"""

"""
#ReLU
x = np.linspace(-10, 10, 100)  
y = np.maximum(0, x)
plt.plot(x, y)
plt.title("ReLU")
plt.grid(True)
plt.show()
"""

"""
#Leaky ReLU
x = np.linspace(-10, 10, 100)
y = np.where(x > 0, x, 0.01 * x)
plt.plot(x, y)
plt.title("Leaky ReLU")
plt.grid(True)
plt.show()
"""

"""
#Softmax
x = np.linspace(-10, 10, 100)
def softmax(x):
    e_x = np.exp(x - np.max(x))  # for numerical stability
    return e_x / e_x.sum(axis=0)
y = softmax(x)
plt.plot(x, y)
plt.title("Softmax")
plt.grid(True)
plt.show()
"""

"""
#Swish
x = np.linspace(-10, 10, 100)
def swish(x):
    return x / (1 + np.exp(-x))
y = swish(x)
plt.plot(x, y)
plt.title("Swish")
plt.grid(True)
plt.show()
"""

"""
#GELU
x = np.linspace(-10, 10, 100)
def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))
y = gelu(x)
plt.plot(x, y)
plt.title("GELU")
plt.grid(True)
plt.show()
"""

"""
#Mish
x = np.linspace(-10, 10, 100)
def mish(x):
    return x * np.tanh(np.log1p(np.exp(x)))
y = mish(x)
plt.plot(x, y)
plt.title("Mish")
plt.grid(True)
plt.show()
"""

"""
#ELU
x = np.linspace(-10, 10, 100)
def elu(x, alpha=1.0):
    return np.where(x >= 0, x, alpha * (np.exp(x) - 1))
y = elu(x)
plt.plot(x, y)
plt.title("ELU")
plt.grid(True)
plt.show()
"""

"""
#SELU
x = np.linspace(-10, 10, 100)
def selu(x):
    alpha = 1.6732632423543772848170429916717
    scale = 1.0507009873554804934193349852946
    return scale * np.where(x >= 0, x, alpha * (np.exp(x) - 1))
y = selu(x)
plt.plot(x, y)
plt.title("SELU")
plt.grid(True)
plt.show()
"""

