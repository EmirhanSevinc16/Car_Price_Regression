import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("cardekho_data.csv")

#print(df.info())
#print(df.head())

#print(df[df.duplicated()])


df = df.drop(df[df.duplicated()].index) # Duplicated Rows Deleted
df = df.reset_index()
#print(df[df.duplicated()])


from sklearn.preprocessing import LabelEncoder

encode_list = ["Fuel_Type","Seller_Type","Transmission"] # Object Catecorical Columns

encoder = LabelEncoder()

for col in encode_list:
    df[col] = encoder.fit_transform(df[col]) # All Columns Are Numeric



X = df.drop(["index","Car_Name","Selling_Price"],axis=1) # Independent Variables
y = df["Selling_Price"] # Target Variable

from sklearn.model_selection import train_test_split

# Splitting Train and Test Groups
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.20,random_state=16)

from sklearn.tree import DecisionTreeRegressor

tree = DecisionTreeRegressor() # Choosing Tree Model

tree.fit(X_train,y_train) # Tree Model is Ready

y_pred_tree = tree.predict(X_test) # Predicting Test Group

from sklearn.metrics import r2_score

print(f"Tree Score----->{r2_score(y_test,y_pred_tree)}")


# HYPERPARAMATER

params_tree = {"criterion" :["squared_error", "friedman_mse", "absolute_error", "poisson"],
               "splitter" : ["best","random"],
               "max_depth" : [3,5,10,15,None],
               "max_features" : ["sqrt","log2",None],
               "min_samples_leaf" : [1,2,5,10]}

from sklearn.model_selection import GridSearchCV

grid_tree = GridSearchCV(estimator=DecisionTreeRegressor(),param_grid=params_tree,cv=2)

grid_tree.fit(X_train,y_train)

print(f"Most Efficent Tree Parameters : {grid_tree.best_params_}")

y_pred_optimized_tree = grid_tree.predict(X_test)

print(f"Optimized Tree Score ------->{r2_score(y_test,y_pred_optimized_tree)}")

from sklearn.tree import plot_tree

plt.subplot(2,1,1)
plot_tree(tree.fit(X_train,y_train),filled=True) # Decision Tree Visualization

plt.subplot(2,1,2)
plot_tree(grid_tree.best_estimator_,filled=True) # Optimized Decision Tree Visualization





import warnings
warnings.filterwarnings("ignore") # Cancelling Errors


from sklearn.svm import SVR # Analizing Same Data With SVR
svr = SVR()

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

svr.fit(X_train_scaled,y_train)

y_pred_svr = svr.predict(X_test_scaled)

print(f"SVR Score------->{r2_score(y_test,y_pred_svr)}")

param_svr = {"kernel" : ["linear","poly","rbf"],
             "gamma" : ["scale","auto"],
             "C" : [1,10,100],
             "degree":[1,2,3,4]}

grid_svr = GridSearchCV(estimator=SVR(),param_grid=param_svr,cv=2)

grid_svr.fit(X_train_scaled,y_train)

print(f"Most Efficent SVR Parameters{grid_svr.best_params_}")

y_pred_svr_opt = grid_svr.predict(X_test_scaled)

print(f"Optimized SVR Score------->{r2_score(y_test,y_pred_svr_opt)}")
plt.show()
