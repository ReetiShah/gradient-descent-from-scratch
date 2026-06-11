import numpy as np
import matplotlib.pyplot as plt

# Define the function
def f(x):
    return 3*x**2 + 2*x + 1

# Define the derivative of the function
def df(x):
    return 6*x + 2

# Parameters
start_x = 5  # Starting value of x
learn_rate = 0.1  # Learning rate
epochs = 20  # Number of iterations

def gradient_descent(start_x, learn_rate, epochs):
    x = start_x
    x_history = [x]
    for i in range(epochs):
        grad = df(x)
        x = x - learn_rate * grad
        x_history.append(x)
        print("Iteration", i+1, "=", x)
    return x_history

# Run Gradient Descent
x_history = gradient_descent(start_x, learn_rate, epochs)

print()
print("Minimum approximately at x =", x_history[epochs])

# Plotting
x_values = np.linspace(-6, 5, 50)
y_values = f(x_values)
plt.figure(figsize = (10, 5))
plt.plot(x_values, y_values, '-r', label = 'Function')
plt.scatter(x_history, [f(x) for x in x_history], color = 'b', label = 'Gradient Descent Steps')
plt.title('Gradient Descent Optimization')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.xlim(-4, 4)   
plt.ylim(-1, 15) 
plt.legend()
plt.grid(True)
plt.show
