# -*- coding: utf-8 -*-
"""
Created on Thu Aug 14 19:46:29 2025

@author: vishal
"""

# =============================================================================
# Business Problem
# =============================================================================
'''
A sample of global companies and their ratings are given for the cocoa bean 
production along with the location of the beans being used. Identify the 
important features in the analysis and accurately classify the companies based 
on their ratings and draw insights from the data. Build ensemble models such 
as Bagging, Boosting, Stacking, and Voting on the dataset given.
'''
# Business Objective
'''

'''
# Business Constraints
'''

'''

# =============================================================================
# Data Injection
# =============================================================================
import pandas as pd
data = pd.read_excel("Coca_Rating_Ensemble.xlsx")
data.head()
'''
   Company         Name   REF  ...  Rating  Bean_Type    Origin
  A. Morin  Agua Grande  1876  ...    3.75             Sao Tome
  A. Morin        Kpime  1676  ...    2.75                 Togo
  A. Morin       Atsane  1676  ...    3.00                 Togo
  A. Morin        Akata  1680  ...    3.50                 Togo
  A. Morin       Quilla  1704  ...    3.50                 Peru
'''

# =============================================================================
# Data Dictionary
# =============================================================================
# Changing Name of Data
data.columns=['com', 'name', 'ref', 'review', 'cocoa_percent', 'com_loc', 'rating', 'type', 'origin']
'''
| Feature Name  | Type                     | Description         | Relevance  |
|---------------|--------------------------|---------------------|------------|
| com           | Qualitative, Nominal     | name of company     | Relevant   |
| name          | Qualitative, Nominal     | name of person      | Irrelevant |
| ref           | Quantitative, Descrete   | Not Identified      | Relevant   |
| review        | Quantitative, Descrete   | review year         | Relevant   |
| cocoa_percent | Quantitative, Continuous | percent of cocoa    | Relevant   |
|               |                          | in beans            |            |
| com_loc       | Quantitative, Nominal    | name of company     | Relevant   |
| rating        | Quantitative, Continuous | rating of coca bean | Relevant   |
| type          | Quantitative, Nominal    | type of bean        | Relevant   |
| origin        | Quantitative, Nominal    | origin of bean      | Relevant   |
'''
data = data.drop('name', axis=1)
# =============================================================================
# Data Cleaning
# =============================================================================
# Null Values 
data.isna().sum()
'''
com              0
name             0
ref              0
review           0
cocoa_percent    0
com_loc          0
rating           0
type             1
origin           1

There are only two null values in the type and origin,
lets fill with most frequent data in column
'''
from statistics import mode
mode(data.type)
''''\xa0'
it print that the most of the types are no declared in the dataset, so we 
replace all '\xa0' value with '' in the dataset or directly label it with 
label encoder first replace null value with mode of column
'''
data['type'] = data['type'].fillna(mode(data.type))
data['origin'] = data['origin'].fillna(mode(data.origin))

data.isna().sum()
'''Now there is no null values in the dataset'''

# Duplicate Values
data.duplicated().sum()
'''There are 15 duplicate values in the dataset, we drop the duplicate values'''
data = data.drop_duplicates()
'''now there is no duplicate values in the dataset'''

# wrong values
import numpy as np
(data['com']==np.number).sum()
'''Zero wrong values in the com'''
(data['ref']<=0).sum() # No
(data['review']<=0).sum() # No
(data['cocoa_percent']<=0).sum() # No
(data['com_loc']==np.number).sum() # No
(data['origin']==np.number).sum() # No

'''Ther are no wrong value in the dataset'''

# =============================================================================
# EDA (Exploratory Data Analysis)
# =============================================================================
import seaborn as sns
import matplotlib.pyplot as plt

sns.distplot(data.ref)
data['ref'].describe()
'''Slightly Left Skewed'''
plt.boxplot(data.ref)
'''No Outliers'''

sns.distplot(data.review)
data['review'].describe()
'''slightly left skewed bu ti dont think it is relevant'''
plt.boxplot(data.review)
'''No Outliers'''

sns.distplot(data.cocoa_percent)
data['cocoa_percent'].describe()
'''Normally Distributed'''
plt.boxplot(data.cocoa_percent)
'''there are lots of outliers are present'''

sns.distplot(data.rating)
data['rating'].describe()
'''Normally Distributed'''
plt.boxplot(data.rating)
'''There are also OUtliers present in the rating column'''

# =============================================================================
# Data Preprocessing
# =============================================================================
# Outliers
from feature_engine.outliers import Winsorizer

winsor = Winsorizer(
    capping_method='iqr',
    fold=1.5,
    tail='both',
    variables=['cocoa_percent', 'rating']
    )

data = winsor.fit_transform(data)

plt.boxplot(data.cocoa_percent)
plt.boxplot(data.rating)
'''Now there are no outliers present in cocoa_percent and rating column'''

# Skewness (Only Left Skewed Data is in Dataset)
from scipy.stats import boxcox
cols = ['ref', 'review']
for col in cols:
    data[col], _ = boxcox(data[col])

# Labeling
from sklearn.preprocessing import LabelEncoder
lb = LabelEncoder()

cols = ['com', 'com_loc', 'type', 'origin']
for col in cols:
    data[col] = lb.fit_transform(data[col])

# Train Data and test Data
X = data.drop('rating', axis=1)
y = data['rating']

# Normalization
def normalization(x):
    return (x-x.min())/(x.max()-x.min())

norm_X = X.apply(normalization)

# Split into train and Test Data
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    norm_X, y,
    random_state=42,
    test_size=0.2
    )

# =============================================================================
# Bagging Model
# =============================================================================
# Model Training
from sklearn.ensemble import BaggingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

reg_model = LinearRegression(fit_intercept=True)
forest_model = RandomForestRegressor(n_estimators=300, max_depth=3, max_features=10)

bag_r = BaggingRegressor(estimator=reg_model)
bag_r.fit(X_train, y_train)

# Model Evaluation
from sklearn.metrics import root_mean_squared_error
train_rmse = root_mean_squared_error(bag_r.predict(X_train), y_train)
test_rmse = root_mean_squared_error(bag_r.predict(X_test), y_test)

print(f"Train RMSE : {train_rmse:.2f}\nTest RMSE : {test_rmse:.2f}")
# Train RMSE : 0.46
# Test RMSE : 0.47

# =============================================================================
# AdaBoost Regression
# =============================================================================
from sklearn.ensemble import AdaBoostRegressor

adaboost = AdaBoostRegressor()
adaboost.fit(X_train, y_train)
# Evaluation
from sklearn.metrics import root_mean_squared_error
adaboost_train =  root_mean_squared_error(adaboost.predict(X_train), y_train)
adaboost_test =  root_mean_squared_error(adaboost.predict(X_test), y_test)

print(f"Train RMSE : {adaboost_train:.2f}\nTest RMSE : {adaboost_test:.2f}")
# Train RMSE : 0.44
# Test RMSE : 0.46

# AdaBoost with RandomForest
from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(n_estimators=100, max_depth=3, bootstrap=True)

ada_forest = AdaBoostRegressor(estimator=rf_model,
                               learning_rate=0.2,
                               n_estimators=100)

ada_forest.fit(X_train, y_train)

from sklearn.metrics import root_mean_squared_error
ada_forest_train =  root_mean_squared_error(ada_forest.predict(X_train), y_train)
ada_forest_test =  root_mean_squared_error(ada_forest.predict(X_test), y_test)

print(f"Train RMSE : {ada_forest_train:.2f}\nTest RMSE : {ada_forest_test:.2f}")
# Train RMSE : 0.43
# Test RMSE : 0.44

# AdaBoost with DecisionTree
from sklearn.tree import DecisionTreeRegressor

dt_model = DecisionTreeRegressor()

ada_decision = AdaBoostRegressor(estimator=dt_model,
                               learning_rate=0.01,
                               n_estimators=50)

ada_decision.fit(X_train, y_train)

from sklearn.metrics import root_mean_squared_error
ada_decision_train =  root_mean_squared_error(ada_decision.predict(X_train), y_train)
ada_decision_test =  root_mean_squared_error(ada_decision.predict(X_test), y_test)

print(f"Train RMSE : {ada_decision_train:.2f}\nTest RMSE : {ada_decision_test:.2f}")
# Train RMSE : 0.05
# Test RMSE : 0.47

# =============================================================================
# Gradient Boosting
# =============================================================================
from sklearn.ensemble import GradientBoostingRegressor

grad_boost = GradientBoostingRegressor()
grad_boost.fit(X_train, y_train)

# Model Evaluation
from sklearn.metrics import root_mean_squared_error
gradboost_train_rmse = root_mean_squared_error(grad_boost.predict(X_train), y_train)
gradboost_test_rmse = root_mean_squared_error(grad_boost.predict(X_test), y_test)

print(f"GradientBoostingRegressor Train RMSE : {gradboost_train_rmse:.2f}")
print(f"GradientBoostingRegressor Test RMSE : {gradboost_test_rmse:.2f}")

# GradientBoostingRegressor Train RMSE : 0.37
# GradientBoostingRegressor Test RMSE : 0.43

from sklearn.model_selection import GridSearchCV
para = {
        'learning_rate' : [0.01, 0.02, 0.1],
        'n_estimators' : [100, 300, 500],
        'max_depth' : [3, 5]
        }

grid_boost = GridSearchCV(estimator = grad_boost, param_grid=para, cv=5)

grid_boost.fit(X_train, y_train)
grid_boost.best_score_

grid_boost.best_params_

new_grad = GradientBoostingRegressor(learning_rate=0.02, 
                                     max_depth=5,
                                     n_estimators=300
                                     )

new_grad.fit(X_train, y_train)

# Model Evaluation
from sklearn.metrics import root_mean_squared_error
new_grad_train_rmse = root_mean_squared_error(new_grad.predict(X_train), y_train)
new_grad_test_rmse = root_mean_squared_error(new_grad.predict(X_test), y_test)

print(f"GradientBoostingRegressor Train RMSE : {new_grad_train_rmse:.2f}")
print(f"GradientBoostingRegressor Test RMSE : {new_grad_test_rmse:.2f}")

# GradientBoostingRegressor Train RMSE : 0.32
# GradientBoostingRegressor Test RMSE : 0.43

# =============================================================================
# Voting Technique
# =============================================================================
from sklearn.ensemble import VotingRegressor

from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression

clf1 = LinearRegression()
clf2 = RandomForestRegressor()
clf3 = DecisionTreeRegressor()

labels = ["Linear regression", "Random Forest Model", "Decision Tree"]


voting = VotingRegressor(estimators=[(labels[0], clf1),
                                               (labels[1], clf2),
                                               (labels[2], clf3)]
                                               )

voting.fit(X_train, y_train)

from sklearn.metrics import root_mean_squared_error

voting_train_rmse = root_mean_squared_error(voting.predict(X_train), y_train)
voting_test_rmse = root_mean_squared_error(voting.predict(X_test), y_test)

print(f"Voting Train RMSE :  {voting_train_rmse:.2f}\nVoting Test RMSE : {voting_test_rmse:.2f}")
# Voting Train RMSE :  0.20
# Voting Test RMSE : 0.45