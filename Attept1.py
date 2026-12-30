# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt



# # Step 1: Prepare the dataset
# X = np.array([1, 2, 3, 7, 8, 9], dtype=float)

# # Step 2: Set FCM parameters
# C = 2
# m = 2
# epsilon = 0.001
# max_iter = 100

# # Step 3: Initialize membership matrix
# U = np.array([
#     [0.9, 0.1],
#     [0.8, 0.2],
#     [0.7, 0.3],
#     [0.3, 0.7],
#     [0.2, 0.8],
#     [0.1, 0.9]
# ])

# J_history = []

# # Step 4: Start FCM iterations
# for iteration in range(max_iter):

#     # Calculate cluster centers
#     centers = np.sum((U ** m) * X[:, None], axis=0) / np.sum(U ** m, axis=0)

#     # Calculate distances between points and centers
#     distances = np.abs(X[:, None] - centers)

#     # Handle exact matches to cluster centers
#     U_new = np.zeros_like(U)

#     for i in range(len(X)):
#         zero_indices = np.where(distances[i] == 0)[0]

#         if len(zero_indices) > 0:
#             U_new[i, zero_indices] = 1 / len(zero_indices)
#         else:
#             weights = distances[i] ** (-2 / (m - 1))
#             U_new[i] = weights / np.sum(weights)

#     # Step 4: Calculate objective function
#     J = np.sum((U_new ** m) * (distances ** 2))

#     J_history.append(J)

#     print(f"Iteration {iteration + 1}: J = {J:.6f}")

#     # Check convergence
#     if np.max(np.abs(U_new - U)) < epsilon:
#         U = U_new
#         break

#     U = U_new

# # Calculate final centers from final memberships
# centers = np.sum((U ** m) * X[:, None], axis=0) / np.sum(U ** m, axis=0)

# # Step 5: Display results
# print("Iterations:", iteration + 1)
# print("Cluster centers:", centers)

# print("\nMembership matrix:")
# print(np.round(U, 4))

# print("\nFinal cluster assignments:")
# labels = np.argmax(U, axis=1)

# for x, label in zip(X, labels):
#     print(f"Point {x}: Cluster {label + 1}")


   
   
# plt.figure(figsize=(9, 3))

# # Plot data points using their dominant cluster
# plt.scatter(
#     X,
#     np.zeros(len(X)),
#     c=labels,
#     cmap="coolwarm",
#     s=100,
#     edgecolors="black"
# )

# # Plot cluster centers
# plt.scatter(
#     centers,
#     np.zeros(len(centers)),
#     marker="X",
#     s=250,
#     c="green",
#     label="Cluster centers"
# )

# plt.xlabel("Data points")
# plt.title("Fuzzy C-Means Clustering")
# plt.yticks([])
# plt.legend()
# plt.grid(True)

# # Plot objective function
# plt.figure(figsize=(6, 4))
# plt.plot(range(1, len(J_history) + 1), J_history, marker='o')
# plt.xlabel("Iteration")
# plt.ylabel("Objective Function J")
# plt.title("FCM Objective Function Convergence")
# plt.grid(True)
# plt.show()
