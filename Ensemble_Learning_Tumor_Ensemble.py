# -*- coding: utf-8 -*-
"""
Created on Wed Aug 13 17:39:10 2025

@author: vishal
"""

# =============================================================================
# Business Problem
# =============================================================================
'''
Most cancers form a lump called a tumour. But not all lumps are cancerous.
Doctors extract a sample from the lump and examine it to find out if it’s 
cancer or not. Lumps that are not cancerous are called benign (be-NINE). Lumps 
that are cancerous are called malignant (muh-LIG-nunt). Obtaining incorrect 
results (false positives and false negatives) especially in a medical 
condition such as cancer is dangerous. So, perform Bagging, Boosting, Stacking, 
and Voting algorithms to increase model performance and provide your insights 
in the documentation.
'''
# Business Objective
'''
Find the Lump is Tumorous or not, which are benign which means not cancerous,
and malignant which means cancerous.
Predict using the information in the datset.
'''
# Business Constraint
'''
Use of proper, accurate data in the dataset.
normalize the data and remove non-scence and irrelevant data and
data columns before the training the model.
'''

# =============================================================================
# Data Injection
# =============================================================================
import pandas as pd
data = pd.read_csv('Tumor_Ensemble.csv')
data.head()
'''
         id diagnosis  ...  symmetry_worst  dimension_worst
0  87139402         B  ...          0.2827          0.06771
1   8910251         B  ...          0.2940          0.07587
2    905520         B  ...          0.2998          0.07881
3    868871         B  ...          0.2102          0.06784
4   9012568         B  ...          0.2487          0.06766
'''

# =============================================================================
# Data Cleaning
# =============================================================================
# Train data

data_train = data.drop(['id', 'diagnosis'], axis=1)
'''Now there is No column irrelevant column and target column so it will
easy to preprocessed'''

# Null Values
data_train.isna().sum()
'''There are no Null Values in the dataset'''

# Duplicates Values
data_train.duplicated().sum()
'''There are no Duplicate Values in the Dataset'''

# Wrong values
(data_train.values<0).sum()
'there are 0 negative (wrong) values in dataset'

(data_train.values==0).sum()
'''there are 78 0 values in datastet'''
for col in data_train.columns :
    print(f"{col} : {(data_train[col] == 0).sum()}")
    
'''
concavity_mean : 13
points_mean : 13
concavity_se : 13
points_se : 13
concavity_worst : 13
points_worst : 13

There are only 3 columns having zero values mean 3 different type 
'mean', 'se' and 'wrost'.

Interpretation : This values can be zero
'''

# Data is cleaned

# =============================================================================
# EDA (Exploratory Data Analysis)
# =============================================================================
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Outliers 

for col in data_train.columns:
    plt.boxplot(data_train[col])
    plt.xlabel(col)
    plt.show(block=True)

'''
radius_mean : 0
texture_mean : 0
perimeter_mean : 0
area_mean : 0
smoothness_mean : 0
compactness_mean : 0
concavity_mean : 0
points_mean : 0
symmetry_mean : 0
dimension_mean : 0
radius_se : 0
texture_se : 0
perimeter_se : 0

There are no Outlires Present
'''

# Skewness
for col in data_train.columns:
    mean = np.mean(data_train[col])
    median = np.median(data_train[col])
    sns.distplot(data_train[col], label=f"mean : {mean:.2f}\nmedian : {median:.2f}")
    plt.legend()
    plt.show(block=True)

from scipy.stats import skew

for col in data_train.columns:
    print(f"{col} : {skew(data_train[col]):.3f}")
'''
radius_mean       : 0.654
texture_mean      : 0.449
perimeter_mean    : 0.699
area_mean         : 0.920
smoothness_mean   : 0.257
compactness_mean  : 0.825
concavity_mean    : 1.021
points_mean       : 1.001
symmetry_mean     : 0.403
dimension_mean    : 0.681
radius_se         : 1.022
texture_se        : 0.739
perimeter_se      : 1.032
area_se           : 1.128
smoothness_se     : 0.779
compactness_se    : 0.988
concavity_se      : 0.914
points_se         : 0.538
symmetry_se       : 0.867
dimension_se      : 0.977
radius_worst      : 0.848
texture_worst     : 0.386
perimeter_worst   : 0.873
area_worst        : 1.046
smoothness_worst  : 0.247
compactness_worst : 0.913
concavity_worst   : 0.807
points_worst      : 0.491
symmetry_worst    : 0.520
dimension_worst   : 0.829

it shows there are all right skewed, so rather than selecting from them
we apply log function to all columns

'''

# =============================================================================
# Dat Preprocessing
# =============================================================================
# Remove Skewness
data_train = np.log1p(data_train)
'''Now there will be no much skewness'''

# label encoding
from sklearn.preprocessing import LabelEncoder
lb = LabelEncoder()
y = lb.fit_transform(data.diagnosis)

# Normalization of data
def normalization(x):
    return (x-x.min())/(x.max()-x.min())

X = data_train.apply(normalization)

# split data into train and test
from sklearn.model_selection  import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    random_state=42,
    test_size=0.2
    )

# Balanced data using SMOTE
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)

from collections import Counter
Counter(y_train)
# {0: 283, 1: 172}

X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

Counter(y_train_resampled)
# {0: 283, 1: 283}

# =============================================================================
# Ensemble Bagging
# =============================================================================
# Training
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import BaggingClassifier

dt_model = DecisionTreeClassifier()
bag_clf = BaggingClassifier(estimator=dt_model,bootstrap=True, bootstrap_features=True)

bag_clf.fit(X_train_resampled, y_train_resampled)

# Evaluation
from sklearn.metrics import accuracy_score

test_score = accuracy_score(bag_clf.predict(X_test), y_test)
train_score = accuracy_score(bag_clf.predict(X_train_resampled), y_train_resampled)

print("Train Accuracy : ", round(train_score, 2))
print("Test Accuracy : ", round(test_score, 2))
# Train Accuracy :  0.99
# Test Accuracy :  0.97

# =============================================================================
# AdaBoost Ensemble Model
# =============================================================================
# Train Model
from sklearn.ensemble import AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
naive_model = GaussianNB()
ada_boost = AdaBoostClassifier(estimator=naive_model,n_estimators=300, learning_rate=0.1)

ada_boost.fit(X_train_resampled, y_train_resampled)

# Evaluation
from sklearn.metrics import accuracy_score

train_score = accuracy_score(ada_boost.predict(X_train_resampled), y_train_resampled)
test_score = accuracy_score(ada_boost.predict(X_test), y_test)

print(f"Train Score : {train_score:.2f}")
print(f"Test Score : {test_score:.2f}")

# Train score : 1.00
# Test score : 0.98

# =============================================================================
# Gradient Boost
# =============================================================================
# Train Model
from sklearn.ensemble import GradientBoostingClassifier

gradient_boost = GradientBoostingClassifier(learning_rate=0.1, n_estimators=300)

gradient_boost.fit(X_train_resampled, y_train_resampled)

# Evaluation
from sklearn.metrics import accuracy_score

train_score_gdb = accuracy_score(gradient_boost.predict(X_train_resampled), y_train_resampled)
test_score_gdb = accuracy_score(gradient_boost.predict(X_test), y_test)

print(f"Training Score : {train_score_gdb:.2f}")
print(f"Testing Score : {test_score_gdb:.2f}")
# Training Score : 1.00
# Testing Score : 0.98

# =============================================================================
# Stacking Technique
# =============================================================================
from mlxtend.classifier import StackingCVClassifier

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.linear_model import LogisticRegression

weak1 = RandomForestClassifier(n_estimators=1)
weak2 = KNeighborsClassifier(n_neighbors=1)
weak3 = GaussianNB()

meta1 = LogisticRegression()

stack_clf = StackingCVClassifier(classifiers=[weak1, weak2, weak3], meta_classifier=meta1)

stack_clf.fit(X_train_resampled, y_train_resampled)

# Evaluation
from sklearn.metrics import accuracy_score

train_score_stack = accuracy_score(stack_clf.predict(X_train_resampled), y_train_resampled)
test_score_stack = accuracy_score(stack_clf.predict(X_test), y_test)

print(f"Training Score : {train_score_stack:.2f}")
print(f"Testing Score : {test_score_stack:.2f}")
# Training Score : 0.99
# Testing Score : 0.96

# =============================================================================
# Voting Technique
# =============================================================================
from sklearn.ensemble import VotingClassifier

from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression

clf1 = RandomForestClassifier()
clf2 =  GaussianNB()
clf3 = LogisticRegression()

label=['Random Forest', 'Naive Bayes Gaussian', 'Logistic regression']

# Hard Voting
hard_voting = VotingClassifier(estimators=[(label[0], clf1),
                                           (label[1], clf2),
                                           (label[2], clf3)],
                               voting="hard")

hard_voting.fit(X_train_resampled, y_train_resampled)

# Evaluation
from sklearn.metrics import accuracy_score
train_score_hard_voting = accuracy_score(hard_voting.predict(X_train_resampled), y_train_resampled)
test_score_hard_voting = accuracy_score(hard_voting.predict(X_test), y_test)

print(f"Training Score : {train_score_hard_voting:.2f}")
print(f"Testing Score : {test_score_hard_voting:.2f}")
# Training Score : 0.98
# Testing Score : 0.97

# Soft Voting
soft_voting = VotingClassifier(estimators=[(label[0], clf1),
                                           (label[1], clf2),
                                           (label[2], clf3)],
                               voting="soft")

soft_voting.fit(X_train_resampled, y_train_resampled)

# Evaluation
from sklearn.metrics import accuracy_score

train_score_soft_voting = accuracy_score(soft_voting.predict(X_train_resampled), y_train_resampled)
test_score_soft_voting = accuracy_score(soft_voting.predict(X_test), y_test)

print(f"Trainng Score : {train_score_soft_voting:.2f}")
print(f"Test Score : {test_score_soft_voting:.2f}")

# Trainng Score : 0.97
# Test Score : 0.97
# =============================================================================