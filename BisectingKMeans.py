import pandas as pd
import numpy as np
import random as rand
import matplotlib.pyplot as plt

def load_dataset(path):
    """
    Load the dataset into a pandas dataframe
    input: path_name for the file
    output: a pandas Dataframe with all the points in the data set
    """
    df = pd.DataFrame()

    try :
        exists = open(path, "r")
        exists.close()
    except FileNotFoundError as e:
        raise ValueError(f"The file path does not exist")

    try: 
        with open(path, 'r') as file:
            lines = file.readlines()

            if not lines or len(lines) == 1:
                raise ValueError("Only 1 data point in the file")

            for line in lines:
                newline = line.strip().split()
                newline.pop(0)
                newline = pd.Series(newline)
                newline = pd.to_numeric(newline)
                df = pd.concat([df, newline.to_frame().T])

            df = df.reset_index()
            df.drop(columns=['index'], inplace=True)
            df = df.astype(float)
            return df
    except Exception as e:
        raise ValueError(f"Error reading file: {e}")

def initialSelection(x,k):
    """
    Chooses k representatives from data without replacement
    input: x-> dataset; k -> number of clusters
    output: k number of representative points 
    """
    # return rand.sample([np.array(row) for index, row in x.iterrows()],k)
    return rand.sample(x, 2)

def computeDistance(x, y):
    """
    Computes the distance between a two points (point and the centroid)
    Input: x -> list, np.array(); y -> list, np.array()
    output: the euclidean distance between two points
    """
    return np.linalg.norm(x - y)

def computeSumfSquare(cluster):
    """
    compute the sum of squared distances within a cluster.
    """
    clus_mean = np.mean(cluster, axis=0)
    sum_of_square_dist = np.mean([computeDistance(np.array(point), np.array(clus_mean))**2 for point in cluster])
    return sum_of_square_dist

def computeClusterRepresentatives(cluster):
    """
    Based on the current cluster compute a new representative
    input: cluster -> cluster lsit
    output: representatives
    """
    return np.mean(cluster, axis=0, dtype=np.float64)

def assignClusterIds(x,k,Y):
    """
    Assign cluster ids to each data point based on computed distance
    input: x-> dataset; k -> number of clusters; Y -> k representatives for k clusters
    output: a nested list for each cluster and the corresponding points assigned to the cluster
    """
    clusters = [[] for _ in range(k)]

    for row in x:
        distance_to_centroid = [computeDistance(np.array(row[0:300]), np.array(centroid[0:300])) for centroid in Y]   # changed row.loc[1:300] to 0:300 bc i changed how i load file
        clusters[np.argmin(distance_to_centroid)].append(row[0:300])                              # append the point to the cluster it belongs to without the clusterID

    return clusters

def kMeans(x, k, maxIter=1000):
    """
    Runs the kMeans algorithm until convergence or maxItterations
    input: x -> dataset; k - number of clusters; maxIter -> max number of allowed iterations
    output: a nested list of clusters and the points inside the cluster for a specified k value
    """
    centroids = initialSelection(x,k)

    convergence = False
    for i in range(maxIter):
        cluster_assignment = assignClusterIds(x, k, centroids)
        new_centroids = [computeClusterRepresentatives(cluster) for cluster in cluster_assignment]
        comp1 = [np.array(centroid) for centroid in centroids]
        comp2 = [np.array(centroid) for centroid in new_centroids]
        convergence = np.array_equiv(comp1, comp2)
        centroids = new_centroids
        if convergence:
            return cluster_assignment
        
    return cluster_assignment

def BisectingkMeans(x, k, maxIter=1000):
    """
    Implements Bisecting K-Means Algorithm
    input: x -> dataset; k - number of clusters; maxIter -> max number of allowed iterations
    output: list of clusters as lists of points
    """

    # Initialize the points into one whole cluster - 327 rows of points and each has 300 columns
    clusters = [x.to_numpy().tolist()]
    
    while len(clusters) < k:
        # Find the largest cluster to split using sum of square distance
        ssds = [computeSumfSquare(cluster) for cluster in clusters]
        largest_idx = np.argmax(ssds)
        largest_cluster = clusters.pop(largest_idx)

        # Apply K-Means with K=2
        new_clusters = kMeans(largest_cluster, 2)
        
        # Add the two new clusters
        for cluster in new_clusters:
            clusters.append(cluster)
    
    return clusters

def a_i(clusters):
    """ 
    calculates a_i (the similarity) of each point to its own cluster
    input: dictionary of cluster values
    output: a list of k * rows (9 * 327) a_i values
    """
    a_list = []
    for clustId, set in clusters.items():
        for cluster in set:
            clust_len = len(cluster)
            for point in range(clust_len): 
                distance = [computeDistance(np.array(cluster[point]),np.array(cluster[i])) for i in range(clust_len) if i != point]
                if (clust_len) != 1: 
                    a_list.append((np.sum(distance)/(clust_len-1)))
                else: a_list.append(0)
    a_list = np.nan_to_num(a_list, copy=True, nan=0)
    return a_list # returns a list of all 1 values for silhouette coefficient calculation


def b_i(clusters):
    """ 
    calculates the dissimilarity of each point to its neighbor
    input: dictionary of cluster values
    output: a list of k * rows (9 * 327) a_i values
    """
    b_list = []
    b = np.inf

    for clustId, set in clusters.items():
        if len(set) != 1:
            for cluster in range(len(set)):
                clust_len = len(set[cluster])
                for point in range(clust_len):
                    distance_to_othercluster_points = [
                        [computeDistance(np.array(set[cluster][point]),np.array(set[other_cluster][otherpoint])) for otherpoint in range(len(set[other_cluster]))] 
                         for other_cluster in range(len(set)) if other_cluster != cluster]
                    
                    distances = [x for x in distance_to_othercluster_points if x != []]
                    mean = [np.mean(distances[i]) for i in range(len(distances))]
                    b = np.min(mean)
                    b_list.append(b)
    return b_list


def silhouetteCoefficient(dataset, clusters):
    """
    Calculate the silhouette coefficient for point 
    and take the mean of it to get the silhouette coefficient for a given cluster
    input: dataset
    output: 

    """
    N = len(dataset)
    a_ = a_i(clusters)
    b_ = [0 for i in range(327)]+ b_i(clusters)
    s_list = []

    silhouette = []

    # calculate  the silhouette coefficient per value 
    lower = 0; upper = 327
    for k in range(len(clusters.values())):
        if k != 0:
            s_list.append([(b_[i]-a_[i])/np.max([a_[i],b_[i]]) for i in range(lower,upper)]) 
            lower += 327
            upper += 327
            upper = min(upper, len(a_))
        else:
            s_list.append([0 for i in range(lower,upper)]) 
            lower += 327
            upper += 327
            upper = min(upper, len(a_))

    # for each cluster calculate the silhouette coefficient
    for row in s_list:
        silhouette.append(np.mean(row))

    return silhouette

def plot_silhouttee(silhouette):
    """
    Plots the silhouette coefficient against the number of clusters
    """
    plt.plot(range(1, len(silhouette) + 1), silhouette, color="darkcyan")
    plt.scatter(range(1, len(silhouette) + 1), silhouette, color="darkorange")
    plt.title("Bisecting KMeans clustering", fontsize=16)
    plt.xlabel('Number of clusters', fontsize=14)
    plt.ylabel('Silhouette coefficient', fontsize=14)
    plt.grid()
    plt.savefig("BisectingKMeans.png")

#load the dataset
path = "./dataset"
rand.seed(1)
df = load_dataset(path)
points_df = df.copy()
clust_dict = {i:BisectingkMeans(points_df,i) for i in range(1,10)}
silhouette = silhouetteCoefficient(points_df, clust_dict)
plot_silhouttee(silhouette)