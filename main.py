import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import numpy as np

print("🚀 Starting K-Means Clustering...")

# 1. GENERATE DATA
print("Step 1: Generating synthetic customer data...")
np.random.seed(42)
income = np.concatenate([np.random.normal(20, 5, 50), np.random.normal(60, 10, 50), np.random.normal(100, 15, 50)])
spending = np.concatenate([np.random.normal(20, 5, 50), np.random.normal(50, 10, 50), np.random.normal(80, 10, 50)])
df = pd.DataFrame({'Income': income, 'SpendingScore': spending})

# 2. THE ELBOW METHOD
print("Step 2: Calculating WCSS for the Elbow Method (this takes a second)...")
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', n_init=10, random_state=42)
    kmeans.fit(df)
    wcss.append(kmeans.inertia_)
print("✅ Elbow calculation complete.")

# 3. APPLY K-MEANS
print("Step 3: Grouping customers into 3 clusters...")
kmeans = KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=42)
y_means = kmeans.fit_predict(df)

# 4. VISUALIZE
print("Step 4: Opening the Graph window... (Check your taskbar!)")

plt.figure(figsize=(12, 5))

# Plot 1: Elbow
plt.subplot(1, 2, 1)
plt.plot(range(1, 11), wcss, marker='o', color='red')
plt.title('The Elbow Method (Find the Bend)')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS Error')

# Plot 2: Clusters
plt.subplot(1, 2, 2)
colors = ['blue', 'green', 'purple']
for i in range(3):
    plt.scatter(df.iloc[y_means == i, 0], df.iloc[y_means == i, 1], s=50, c=colors[i], label=f'Group {i+1}')

# Centroids
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=200, c='yellow', marker='X', label='Centers')
plt.title('Customer Segments')
plt.xlabel('Income')
plt.ylabel('Spending')
plt.legend()

print("🏁 Code finished. If no window appeared, look for a 'Python' or 'Figure 1' icon in your Windows Taskbar.")
plt.show()