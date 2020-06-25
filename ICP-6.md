## ICP 6

### The program is divided into 4 questions:

# Question 1:
Apply K means clustering in this data set provided below:
* Remove any null values by the mean.
* Use the elbow method to find a good number of clusters with the KMeans algorithm
# Question 2:
Calculate the silhouette score for the above clustering
# Question 3:
Try feature scaling to see if it will improve the Silhouette score
# Question 4
Apply PCA on the same dataset.


Program Description:
1. The first part of the question is to apply K means clustering on the data set for credit card. 
2. the k means algorithm inputs the number of clusters k and the dataset. 
3. After importing the libraries to read the file, next step is to get the null values and remove it from the dataset.
4. After removing the null values from the dataset, we will standardize the data using a scaler.
5. The next step is to find the number of clusters in the data using the elbow criterion.
6. The elbow method is used to run k-means clustering on this dataset for a range of values of k (e.g k=1 to 10), for each value of k which is followed by calculation of the sum of squared errors (SSE).
7. Next step is to calculate the mean distance between data points and their cluster.
8. We run the algorithm for different values of k and plot the values of k against SSE.
9. From the given values we select a k value for elbow point.

Silhouette Score
10. The next step after applying k means algorithm is to perform evaluation by calculating silhouette score 
11. The score will help in deducing the mean distance between a sample and all other points in the same class and the next cluster.
12. The silhouette is plotted against the number of clusters.

Feature Scaling
13. The feature scaling is used for data normalization.
14. This is applied to features in the dataset for efficient calculation.
15. After feature scaling the PCA is applied on dataset 

PCA on dataset

16. After scaling the data PCA is performed.
17. The data is transformed onto a unit scale
18. Two principal components are selected.
19. The final result is plotted featuring the k means clusters and centroids 
 

### Program / Source Code

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

df = pd.read_csv("C:/Users/Devna Chaturvedi/Desktop/Summer Semester - Python/Lesson 6/Python_Lesson6/CC.csv")
df.head()
print(df.head())
df = df.drop('CUST_ID', axis = 1)

df.head(2)

print(str(df.shape))
print(df.isnull().sum().sum())
df = df.dropna(how = 'any')
print(str(df.shape))
df.fillna(method ='ffill', inplace = True)


* to Standardize data
scaler = StandardScaler()
scaled_df = scaler.fit_transform(df)

* to Normalizing the Data
normalized_df = normalize(scaled_df)

* Converting the numpy array into a pandas DataFrame
normalized_df = pd.DataFrame(normalized_df)

* Reducing the dimensions of the data
pca = PCA(n_components=2)
X_principal = pca.fit_transform(normalized_df)
X_principal = pd.DataFrame(X_principal)
X_principal.columns = ['P1', 'P2']

X_principal.head(2)
print(X_principal.head(2))
sse = {}
for k in range(1, 10):
    kmeans = KMeans(n_clusters=k, max_iter=1000).fit(X_principal)
    sse[k] = kmeans.inertia_ # Inertia: Sum of distances of samples to their closest cluster center
plt.figure()
plt.plot(list(sse.keys()), list(sse.values()))
plt.xlabel("Number of cluster")
plt.ylabel("SSE")
plt.show()
silhouette_scores = []

for n_cluster in range(2, 8):
    silhouette_scores.append(
        silhouette_score(X_principal, KMeans(n_clusters=n_cluster).fit_predict(X_principal)))


* Plotting a bar graph to compare the results
k = [2, 3, 4, 5, 6, 7]
plt.bar(k, silhouette_scores)
plt.xlabel('Number of clusters', fontsize=10)
plt.ylabel('Silhouette Score', fontsize=10)
plt.show()
kmeans = KMeans(n_clusters=3)
kmeans.fit(X_principal)
print(kmeans.fit(X_principal))
* Visualizing the clustering
plt.scatter(X_principal['P1'], X_principal['P2'],c = KMeans(n_clusters = 3).fit_predict(X_principal), cmap =plt.cm.winter)
plt.show()
* Step size of the mesh. Decrease to increase the quality of the VQ.
h = .01
* point in the mesh [x_min, x_max]x[y_min, y_max].

* Plot the decision boundary. For that, we will assign a color to each
x_min, x_max = X_principal['P1'].min() - 1, X_principal['P1'].max() + 1
y_min, y_max = X_principal['P2'].min() - 1, X_principal['P2'].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
* Obtain labels for each point in mesh. Use last trained model.

Z = kmeans.predict(np.array(list(zip(xx.ravel(), yy.ravel()))))

* Put the result into a color plot
Z = Z.reshape(xx.shape)
plt.figure(1)
plt.clf()
plt.imshow(Z, interpolation='nearest',
           extent=(xx.min(), xx.max(), yy.min(), yy.max()),
           cmap=plt.cm.winter,
           aspect='auto', origin='lower')

plt.plot(X_principal['P1'], X_principal['P2'], 'k.', markersize=1)
* Plot the centroids as a red X
centroids = kmeans.cluster_centers_
plt.scatter(centroids[:, 0], centroids[:, 1],marker='o', s=10, linewidths=3,color='r', zorder=10)
plt.title('K-means clustering on the credit card dataset (PCA-reduced data)\n'
'Centroids are marked with red circle')
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.show()

# Output:

"C:\Users\Devna Chaturvedi\anaconda3\envs\om\python.exe" "C:/Users/Devna Chaturvedi/PycharmProjects/untitled/ICP 6.py"
  CUST_ID      BALANCE  ...  PRC_FULL_PAYMENT  TENURE
0  C10001    40.900749  ...          0.000000      12
1  C10002  3202.467416  ...          0.222222      12
2  C10003  2495.148862  ...          0.000000      12
3  C10004  1666.670542  ...          0.000000      12
4  C10005   817.714335  ...          0.000000      12

[5 rows x 18 columns]
(8950, 17)
314
(8636, 17)
         P1        P2
0 -0.481788 -0.692991
1 -0.537375  0.527807
KMeans(n_clusters=3)

Process finished with exit code 0







