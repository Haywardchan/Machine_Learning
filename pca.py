import numpy as np
from sklearn.decomposition import PCA
X = np.random.randn(5,20)
pca = PCA(n_components=2)
pca.fit(X)
Y = pca.transform(X)
print(X)
print(Y)