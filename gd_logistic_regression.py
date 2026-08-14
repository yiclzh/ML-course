import numpy as np
import matplotlib

matplotlib.use("TkAgg")  # swap for "Qt5Agg" if you have PyQt5/PySide installed
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

from logreg_utils import (
    sigmoid,
    compute_cost_logistic,
    plot_data,
    plot_tumor_data,
    plot_decision_boundary,
    gradient_descent,
)

plt.style.use("seaborn-v0_8-whitegrid")


# ---------------------------------------------------------------------------
# 1. Sigmoid curve
# ---------------------------------------------------------------------------
def demo_sigmoid():
    z = np.linspace(-10, 10, 200)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(z, sigmoid(z), c="b", linewidth=2)
    ax.set_title("Sigmoid function")
    ax.set_xlabel("z")
    ax.set_ylabel("sigmoid(z)")
    ax.axhline(0.5, c="gray", linestyle="--", linewidth=1)
    ax.axvline(0, c="gray", linestyle="--", linewidth=1)
    plt.show()


# ---------------------------------------------------------------------------
# 2. Tumor-size style 1-D classification scatter
# ---------------------------------------------------------------------------
def demo_tumor_scatter():
    rng = np.random.default_rng(1)
    x_benign = rng.normal(3, 1, 8)
    x_malignant = rng.normal(7, 1, 8)
    x = np.concatenate([x_benign, x_malignant])
    y = np.concatenate([np.zeros(8), np.ones(8)])

    fig, ax = plt.subplots(figsize=(6, 4))
    plot_tumor_data(x, y, ax=ax)
    ax.set_title("Tumor size vs outcome (synthetic data)")
    plt.show()


# ---------------------------------------------------------------------------
# 3. 2-feature scatter + decision boundary (after fitting w, b)
# ---------------------------------------------------------------------------
def demo_decision_boundary():
    rng = np.random.default_rng(0)
    X_pos = rng.normal(loc=[2, 2], scale=0.6, size=(20, 2))
    X_neg = rng.normal(loc=[-1, -1], scale=0.6, size=(20, 2))
    X = np.vstack([X_pos, X_neg])
    y = np.concatenate([np.ones(20), np.zeros(20)])

    w = np.zeros(2)
    b = 0.0
    w, b, cost_hist = gradient_descent(X, y, w, b, alpha=0.1, num_iters=2000)
    print(f"Fitted w={w}, b={b:.3f}, final cost={cost_hist[-1]:.4f}")

    fig, ax = plt.subplots(figsize=(6, 5))
    plot_decision_boundary(X, y, w, b, ax=ax)
    ax.set_title("Logistic regression decision boundary")
    plt.show()


# ---------------------------------------------------------------------------
# 4. Interactive w/b explorer (slider version of plt_quad_logistic)
# ---------------------------------------------------------------------------
def demo_interactive_explorer():
    rng = np.random.default_rng(1)
    x_benign = rng.normal(3, 1, 8)
    x_malignant = rng.normal(7, 1, 8)
    x = np.concatenate([x_benign, x_malignant])
    y = np.concatenate([np.zeros(8), np.ones(8)])
    X = x.reshape(-1, 1)

    w_init, b_init = 1.0, -5.0

    fig, ax = plt.subplots(figsize=(7, 5))
    plt.subplots_adjust(bottom=0.3)

    plot_tumor_data(x, y, ax=ax)
    z_line = np.linspace(x.min() - 2, x.max() + 2, 200)
    (curve,) = ax.plot(z_line, sigmoid(w_init * z_line + b_init),
                       c="green", linewidth=2, label="sigmoid(wx+b)")
    ax.legend(loc="upper left")
    cost0 = compute_cost_logistic(X, y, np.array([w_init]), b_init)
    title = ax.set_title(f"w={w_init:.2f}, b={b_init:.2f}, cost={cost0:.3f}")

    ax_w = plt.axes([0.2, 0.15, 0.6, 0.03])
    ax_b = plt.axes([0.2, 0.08, 0.6, 0.03])
    slider_w = Slider(ax_w, "w", -5.0, 5.0, valinit=w_init)
    slider_b = Slider(ax_b, "b", -20.0, 20.0, valinit=b_init)

    def update(_val):
        w = slider_w.val
        b = slider_b.val
        curve.set_ydata(sigmoid(w * z_line + b))
        cost = compute_cost_logistic(X, y, np.array([w]), b)
        title.set_text(f"w={w:.2f}, b={b:.2f}, cost={cost:.3f}")
        fig.canvas.draw_idle()

    slider_w.on_changed(update)
    slider_b.on_changed(update)

    plt.show()


if __name__ == "__main__":
    demo_sigmoid()
    demo_tumor_scatter()
    demo_decision_boundary()
    demo_interactive_explorer()
