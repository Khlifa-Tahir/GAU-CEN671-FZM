import numpy as np
import matplotlib.pyplot as plt

# Step 1: Prepare the dataset (columns: x1, x2, one-hot class label)
data = np.load("datasets.npz")
train, test = data["transet"], data["testset"]
X, y = train[:, :2], train[:, 2:].argmax(axis=1)
X_test, y_test = test[:, :2], test[:, 2:].argmax(axis=1)

# Step 2: Set FCM parameters
C = 4            # number of clusters
m = 2
epsilon = 0.001
max_iter = 100

# Step 3: Initialize membership matrix randomly (each row sums to 1)
rng = np.random.default_rng(42)
U = rng.random((len(X), C))
U /= U.sum(axis=1, keepdims=True)


def compute_centers(X, U):
    W = U ** m
    return (W.T @ X) / W.sum(axis=0)[:, None]          # shape (C, 2)


def compute_distances(X, centers):
    # Euclidean distance from every point to every center, shape (N, C)
    return np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)


def compute_memberships(distances):
    exact = distances == 0
    weights = np.where(exact, 1.0, distances) ** (-2 / (m - 1))
    rows = exact.any(axis=1)
    weights[rows] = exact[rows]                        # point sits on a center
    return weights / weights.sum(axis=1, keepdims=True)


# Step 4: FCM iterations
J_history = []
for iteration in range(max_iter):
    centers = compute_centers(X, U)
    distances = compute_distances(X, centers)
    U_new = compute_memberships(distances)

    J = np.sum((U_new ** m) * (distances ** 2))
    J_history.append(J)
    print(f"Iteration {iteration + 1}: J = {J:.6f}")

    converged = np.max(np.abs(U_new - U)) < epsilon
    U = U_new
    if converged:
        break

# Final centers and memberships (consistent with each other)
centers = compute_centers(X, U)
U = compute_memberships(compute_distances(X, centers))
labels = U.argmax(axis=1)
test_labels = compute_memberships(compute_distances(X_test, centers)).argmax(axis=1)

# Step 5: Display results
print("Iterations:", iteration + 1)
print("Cluster centers:\n", centers)
print("\nFirst 10 memberships:\n", np.round(U[:10], 4))
print("\nCluster sizes (train):", np.bincount(labels, minlength=C))


def agreement(pred, true):
    # Cluster numbers are arbitrary, so map each cluster to its majority class
    mapping = np.array([np.bincount(y[labels == k], minlength=2).argmax()
                        for k in range(C)])
    return np.mean(mapping[pred] == true)


print(f"Train agreement with labels: {agreement(labels, y):.2%}")
print(f"Test agreement with labels:  {agreement(test_labels, y_test):.2%}")

# Plot clusters next to the true classes
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(X[:, 0], X[:, 1], c=labels, cmap="coolwarm", s=12)
axes[0].scatter(centers[:, 0], centers[:, 1], marker="X", s=250, c="green",
                edgecolors="black", label="Cluster centers")
axes[0].set_title("Fuzzy C-Means Clustering")
axes[0].legend()
axes[1].scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=12)
axes[1].set_title("True labels")
for ax in axes:
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_aspect("equal")
    ax.grid(True)
plt.tight_layout()

# Plot objective function
plt.figure(figsize=(6, 4))
plt.plot(range(1, len(J_history) + 1), J_history, marker="o")
plt.xlabel("Iteration")
plt.ylabel("Objective Function J")
plt.title("FCM Objective Function Convergence")
plt.grid(True)
plt.show()