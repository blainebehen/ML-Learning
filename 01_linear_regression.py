import numpy as np
import matplotlib.pyplot as plt

x1 = np.random.uniform(-10, 10, 100)
y1 = 3 + 0.5 * x1 + np.random.normal(0, 5, 100)


def brute_force_regression(x, y):
    theta0 = np.linspace(0, 10, 1001).reshape(-1, 1, 1)
    theta1 = np.linspace(-1, 1, 1001).reshape(1, -1, 1)
    x = x.reshape(1, 1, -1)
    y = y.reshape(1, 1, -1)

    loss_matrix = ((theta0 + theta1 * x - y) ** 2).sum(axis=2)

    i_best, j_best = np.unravel_index(np.argmin(loss_matrix), loss_matrix.shape)
    return theta0[i_best, 0, 0], theta1[0, j_best, 0], loss_matrix[i_best, j_best]


def closed_form_regression(x, y):
    design_matrix = np.column_stack((np.ones(len(x)), x))
    w = np.linalg.solve(design_matrix.T @ design_matrix, design_matrix.T @ y)
    loss = np.sum((w[0] + w[1] * x - y) ** 2)
    return w[0], w[1], loss


b0, b1, bl = brute_force_regression(x1, y1)
c0, c1, cl = closed_form_regression(x1, y1)

print(f"brute force:\n beta0: {b0}\n beta1: {b1}\n loss: {bl}\n")
print(f"closed form:\n beta0: {c0}\n beta1: {c1}\n loss: {cl}\n")

x_line = np.linspace(-10, 10, 100)
plt.scatter(x1, y1)
plt.plot(x_line, b0 + b1 * x_line, label="brute force")
plt.plot(x_line, c0 + c1 * x_line, "--", label="closed form")
plt.legend()
plt.show()
