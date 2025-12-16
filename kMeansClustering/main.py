import random
import math

def calculate_euclidean_distance(point1, point2):
    """
    Calculates the distance between two points (lat, lon).
    Formula: sqrt((x2 - x1)^2 + (y2 - y1)^2)
    """
    sum_squared_diffs = 0
    for i in range(len(point1)):
        diff = point1[i] - point2[i]
        sum_squared_diffs += diff ** 2
    return math.sqrt(sum_squared_diffs)

def calculate_centroid_mean(cluster_points):
    """
    Calculates the average (mean) coordinate of a group of points.
    Example: [(1,2), (3,4)] -> Mean: (2, 3)
    """
    if not cluster_points:
        return None

    # Number of dimensions (e.g., 2 for lat/lon)
    num_dimensions = len(cluster_points[0])
    num_points = len(cluster_points)
    
    new_centroid = []
    
    for dim in range(num_dimensions):
        # Sum up all x's (or y's)
        dim_sum = sum(point[dim] for point in cluster_points)
        # Calculate average
        dim_mean = dim_sum / num_points
        new_centroid.append(dim_mean)
        
    return tuple(new_centroid)

def k_means(dataset, k, max_iterations=100):
    """
    Main K-Means Algorithm following the 4 steps.
    """
    
    # --- STEP 1: INITIALIZE ---
    # Pick 'k' random points from the dataset to be our starting centroids.
    centroids = random.sample(dataset, k)
    
    print(f"Step 1: Initialized {k} centroids.")
    
    for iteration in range(max_iterations):
        # Create empty clusters for this round
        # We use a dictionary or list of lists to hold points for each centroid index
        clusters = [[] for _ in range(k)]
        
        # --- STEP 2: ASSIGNMENT ---
        # Associate each data point with the nearest centroid.
        for point in dataset:
            shortest_distance = float('inf')
            nearest_centroid_index = -1
            
            # Compare this point against every centroid
            for i, centroid in enumerate(centroids):
                distance = calculate_euclidean_distance(point, centroid)
                if distance < shortest_distance:
                    shortest_distance = distance
                    nearest_centroid_index = i
            
            # Assign point to the closest cluster
            clusters[nearest_centroid_index].append(point)
            
        # --- STEP 3: UPDATE ---
        # Recalculate the centroid of each cluster by taking the mean.
        new_centroids = []
        for cluster_points in clusters:
            if not cluster_points:
                # Handle edge case: If a cluster has no points, keep the old centroid
                # (Or you could pick a new random point)
                # For this implementation, we'll keep the old one to avoid errors.
                # We need to find which index this empty cluster belongs to.
                # Since we are iterating in order, len(new_centroids) matches current index.
                current_idx = len(new_centroids)
                new_centroids.append(centroids[current_idx])
            else:
                mean_point = calculate_centroid_mean(cluster_points)
                new_centroids.append(mean_point)
        
        # --- STEP 4: CONVERGENCE CHECK ---
        # If centroids haven't changed, we are done.
        if new_centroids == centroids:
            print(f"Converged after {iteration + 1} iterations.")
            return centroids, clusters
        
        # Update centroids for the next iteration
        centroids = new_centroids
        
    print(f"Reached max iterations ({max_iterations}) without perfect convergence.")
    return centroids, clusters

# --- TEST DATA AND EXECUTION ---

if __name__ == "__main__":
    # Sample Data: (Latitude, Longitude)
    # Group A: Roughly near (0, 0)
    # Group B: Roughly near (10, 10)
    # Group C: Roughly near (20, 20)
    coordinates = [
        (0.5, 0.5), (1.0, 0.8), (0.2, 0.4),  # Cluster 1ish
        (10.5, 10.2), (9.8, 10.1), (10.0, 9.9), # Cluster 2ish
        (20.1, 20.5), (19.8, 20.2), (20.3, 20.0) # Cluster 3ish
    ]

    k_value = 2
    final_centroids, final_clusters = k_means(coordinates, k_value)

    print("\n--- Final Results ---")
    for i, centroid in enumerate(final_centroids):
        print(f"\nCluster {i+1} Centroid: {centroid}")
        print(f"Points: {final_clusters[i]}")