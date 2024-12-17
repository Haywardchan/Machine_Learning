import numpy as np
from sklearn import linear_model
import matplotlib.pyplot as plt
reg = linear_model.Lasso(alpha= 0.5)
rng = np.random.RandomState( 42)
x = 10 * rng.rand(50,1)
y = 2 * x - 1 + rng.randn(50,1)
x_train = x
for ii in range(19):# add unnecessary dimensions
    z = rng.rand(50,1)
    x_train = np.concatenate((x_train,z),axis= 1)
reg.fit(x_train,y) #using 20 parameters
y_pred = reg.predict(x_train)
plt.scatter(x, y_pred)
print(reg.coef_.shape)
plt.show()
