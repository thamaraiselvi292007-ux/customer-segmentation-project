import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load dataset
data = pd.read_csv("customers.csv")

print("\nCustomer Data:")
print(data)

# Select features
X = data[["AnnualIncome", "SpendingScore"]]

# Apply KMeans
kmeans = KMeans(n_clusters=3, random_state=42)
data["Cluster"] = kmeans.fit_predict(X)

print("\nClustered Data:")
print(data)

# Save result
data.to_csv("segmented_customers.csv", index=False)

# Plot clusters
plt.scatter(
    data["AnnualIncome"],
    data["SpendingScore"],
    c=data["Cluster"]
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation")
plt.show()

print("\nProject Completed Successfully!")