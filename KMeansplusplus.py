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
        # Check if file exists in the relative path
        exists = open(path, "r")    
        exists.close()
    except FileNotFoundError as e:
        raise ValueError(f"The file path does not exist {e}")

    try: 
        with open(path, 'r') as file:
            lines = file.readlines()

            if not lines or len(lines) == 1:
                # If there is only one data point raise error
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
    Chooses k representatives based on maximum distance from representatives
    input: x-> dataset; k -> number of clusters
    output: k number of representative points 
    """
    representatives = []
    dataset = [np.array(row) for index, row in x.iterrows()]
    representatives.append(rand.choice([np.array(row) for index, row in x.iterrows()])) 

    if k != 1:
        for i in range(1,k):
            min_distance = []
            for point in dataset:
                # compute distance for each point in the cluster and find the smallest distance
                distances = np.min([computeDistance(point[:300], representative[:300]) for representative in representatives])
                min_distance.append(distances)
            # Make a list of all the probabilities for each chose 'minimum' point.
            probability_dist = [d/np.sum(min_distance) for d in min_distance]
            # get the index of the randomly chosen value babsed on the calculated weights
            random_idx = rand.choices(range(len(probability_dist)),weights=probability_dist,k=1)
            # Append the new representative to list 
            representatives.append(dataset[random_idx[0]])
      
    return representatives

def computeDistance(x,y):
    """
    Computes the distance between a two points (point and the centroid)
    Input: x -> list, np.array(); y -> list, np.array()
    output: the euclidean distance between two points
    """
    return np.linalg.norm(x-y)

def computeClusterRepresentatives(cluster):
    """
    Based on the current cluster compute a new representative
    input: cluster -> list of points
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

    for index,row in x.iterrows():
        # Assign cluster ids to each data point based on computed distance
        distance_to_centroid = [computeDistance(row.loc[:299], centroid[0:300]) for centroid in Y]
        clusters[np.argmin(distance_to_centroid)].append(row.loc[:299])
        row['clusterID'] = np.argmin(distance_to_centroid)

    return clusters

def kMeans(x, k, maxIter=1000):
    """
    Runs the kMeans algorithm until convergence or maxItterations
    input: x -> dataset; k - number of clusters; maxIter -> max number of allowed iterations
    output: a nested list of clusters and the points inside the cluster for a specified k value
    """

    # Initialise the centroids
    centroids = initialSelection(x,k)
    x.loc[:,'clusterID'] = None

    convergence = False
    for i in range(maxIter):
        # Perform the K-means algoirthm until it converges or the max iterration is reached
        cluster_assignment = assignClusterIds(x, k, centroids)
        new_centroids = [computeClusterRepresentatives(cluster) for cluster in cluster_assignment]
        comp1 = [np.array(centroid) for centroid in centroids]
        comp2 = [np.array(centroid) for centroid in new_centroids]
        convergence = np.array_equiv(comp1, comp2)
        centroids = new_centroids
        if convergence:
            return cluster_assignment
        
    return cluster_assignment

def a_i(clusters):
    """ 
    calculates a_i (the similarity) of each point to its own cluster
    input: dictionary of cluster values
    output: a list of k * rows (9 * 327) a_i values
    """
    a_list = []

    # Compute the a(i) values for each cluster for each k and append then all in a list
    for clustId, set in clusters.items():
        for cluster in set:
            clust_len = len(cluster)
            for point in range(clust_len): 
                distance = [computeDistance(np.array(cluster[point]),np.array(cluster[i])) for i in range(clust_len) if i != point]
                a_list.append((np.sum(distance)/(clust_len-1)))

    return a_list 


def b_i(clusters):
    """ 
    calculates the dissimilarity of each point to its neighbor
    input: dictionary of cluster values
    output: a list of k * rows (9 * 327) a_i values
    """
    b_list = []
    b = np.inf

     # Compute the b(i) values for each cluster for each k and append then all in a list
    for clustId, set in clusters.items():
        if len(set) != 1:
            for cluster in range(len(set)):
                clust_len = len(set[cluster])
                for point in range(clust_len):
                    distance_to_othercluster_points = [
                        [computeDistance(np.array(set[cluster][point]),np.array(set[other_cluster][otherpoint])) for otherpoint in range(len(set[other_cluster]))] 
                         for other_cluster in range(len(set)) if other_cluster != cluster]
                    
                    # Calculates the distance of a point to every other point in a neighbor 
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
    Plots the silhouette coefficient against the number of clusters to determine best number of clusters
    input: the silhouette values
    output: A plot of the silhouette values vs the number of clusters
    """
    plt.plot(range(1, len(silhouette)+1),silhouette, color="darkcyan")
    plt.scatter(range(1, len(silhouette)+1),silhouette, color="darkorange")
    plt.title("K-means++ clustering", fontsize=16)
    plt.xlabel('Number of clusters', fontsize=14)
    plt.ylabel('Silhouette coefficient', fontsize=14)
    plt.grid()
    plt.savefig("KMeansPlusPlus.png")


#load the dataset
path = "./dataset"
rand.seed(2)
df = load_dataset(path)
clust_dict = {i:kMeans(df,i) for i in range(1,10)}
silhouette = silhouetteCoefficient(df, clust_dict)
plot_silhouttee(silhouette)

