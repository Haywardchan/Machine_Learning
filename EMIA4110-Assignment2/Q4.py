import numpy as np

# Define the points and initial cluster centers
points = np.array([(3, 1), (3, 2), (4, 1), (4, 2), (1, 3), (1, 4), (2, 3), (2, 4)])
initial_centers = np.array([(0, 4), (3, 3)])

def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))

def k_means(points, initial_centers, max_iterations=100):
    centers = initial_centers
    for _ in range(max_iterations):
        # Assign points to the nearest center
        clusters = {}
        for point in points:
            distances = [euclidean_distance(point, center) for center in centers]
            closest_center = np.argmin(distances)
            if closest_center not in clusters:
                clusters[closest_center] = []
            clusters[closest_center].append(point)

        # Update centers
        new_centers = np.array([np.mean(clusters[i], axis=0) for i in clusters.keys()])
        
        # Check for convergence
        if np.all(centers == new_centers):
            break
        centers = new_centers

    return clusters, centers

clusters, final_centers = k_means(points, initial_centers)

# Print the results
for cluster_id, cluster_points in clusters.items():
    print(f"Cluster {cluster_id + 1}: {np.array([list(pt) for pt in cluster_points])}")
print(f"The Final Centers of the Clusters: {final_centers}")

