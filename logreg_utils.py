import numpy as np
import matplotlib.pyplot as plt


def sigmoid(z):
    """Sigmoid activation: 1 / (1 + e^-z). Works on scalars or numpy arrays."""
    z = np.clip(z, -500, 500)  # avoid overflow warnings for very negative z
    return 1.0 / (1.0 + np.exp(-z))


def compute_cost_logistic(X, y, w, b, lambda_=0.0):
    """
    Binary cross-entropy cost for logistic regression, with optional L2 reg.

    X : (m, n) feature matrix
    y : (m,)   labels, 0 or 1
    w : (n,)   weights
    b : scalar bias
    """
    m = X.shape[0]
    z = X @ w + b
    f_wb = sigmoid(z)
    eps = 1e-12  # keeps log() finite when f_wb hits exactly 0 or 1
    cost = -np.mean(y * np.log(f_wb + eps) + (1 - y) * np.log(1 - f_wb + eps))
    if lambda_ > 0:
        cost += (lambda_ / (2 * m)) * np.sum(w ** 2)
    return cost


def compute_gradient_logistic(X, y, w, b, lambda_=0.0):
    """Gradient of the cost above w.r.t. w and b (handy if you go on to gradient descent)."""
    m = X.shape[0]
    z = X @ w + b
    f_wb = sigmoid(z)
    err = f_wb - y
    dj_dw = (X.T @ err) / m + (lambda_ / m) * w
    dj_db = np.mean(err)
    return dj_dw, dj_db


def gradient_descent(X, y, w_in, b_in, alpha, num_iters, lambda_=0.0):
    """Simple batch gradient descent. Returns final w, b and cost history."""
    w, b = w_in.copy(), b_in
    cost_history = []
    for i in range(num_iters):
        dj_dw, dj_db = compute_gradient_logistic(X, y, w, b, lambda_)
        w -= alpha * dj_dw
        b -= alpha * dj_db
        if i % max(1, num_iters // 100) == 0:
            cost_history.append(compute_cost_logistic(X, y, w, b, lambda_))
    return w, b, cost_history


def plot_data(X, y, ax=None, pos_label="y=1", neg_label="y=0"):
    """Scatter-plot 2-feature data, color/marker coded by class."""
    if ax is None:
        _, ax = plt.subplots()
    pos = y == 1
    neg = y == 0
    ax.scatter(X[pos, 0], X[pos, 1], marker="x", c="red", label=pos_label)
    ax.scatter(X[neg, 0], X[neg, 1], marker="o",
               facecolors="none", edgecolors="blue", label=neg_label)
    ax.set_xlabel("feature 1")
    ax.set_ylabel("feature 2")
    ax.legend(loc="best")
    return ax


def plot_tumor_data(x, y, ax=None):
    """1-D scatter in the style of the course's tumor-size example (x=size, y=0/1)."""
    if ax is None:
        _, ax = plt.subplots()
    pos = y == 1
    neg = y == 0
    ax.scatter(x[pos], y[pos], marker="x", c="red", s=80, label="malignant (y=1)")
    ax.scatter(x[neg], y[neg], marker="o", facecolors="none",
               edgecolors="blue", s=80, label="benign (y=0)")
    ax.set_ylim(-0.1, 1.1)
    ax.set_xlabel("tumor size")
    ax.set_ylabel("outcome")
    ax.legend(loc="best")
    return ax


def plot_decision_boundary(X, y, w, b, ax=None):
    """For 2-feature data: scatter the points and draw the w.x + b = 0 line."""
    if ax is None:
        _, ax = plt.subplots()
    plot_data(X, y, ax=ax)
    x0 = np.array([X[:, 0].min() - 1, X[:, 0].max() + 1])
    if abs(w[1]) > 1e-8:
        x1 = -(w[0] * x0 + b) / w[1]
        ax.plot(x0, x1, c="green", linewidth=2, label="decision boundary")
    else:
        # boundary is vertical: w0*x0 + b = 0  =>  x0 = -b/w0
        xv = -b / w[0]
        ax.axvline(xv, c="green", linewidth=2, label="decision boundary")
    ax.legend(loc="best")
    return ax



