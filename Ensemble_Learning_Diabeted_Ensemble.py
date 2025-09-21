     # -*- coding: utf-8 -*-
"""
Created on Sat Aug  9 22:55:38 2025

@author: vishal
"""

# =============================================================================
# Busniess Problem
# =============================================================================
'''
Given is the diabetes dataset. Build an ensemble model to correctly classify the
outcome variable and improve your model prediction by using GridSearchCV. You
must apply Bagging, Boosting, Stacking, and Voting on the dataset.
'''
# Business Objective 
'''
classifying the outcome with great accuracy with Bossting Methods
and and other Ensemble Techniques Decision tree.
classify proper diabeties person from feature adn values.
'''
# Business Constraints
'''
do not miss diabetic person from classifying
'''

# =============================================================================
# Data Dictionary
# =============================================================================

# | Feature Name | Type                     | Discription                   | Relevance |
# | preg         | Quantitative, Descrete   | Number of times pregnant      | Relevant  |
# | glucose      | Quantitative, Descrete   | Plasma gluscose concentration | Releance  |
# | bp           | Quantitative, Descrete   | Diatolic blood pressure       | Relevant  |
# | skin_thick   | Quantitative, Descrete   | Triceps skin fold thickness   | Relevant  |
# | ser_ins      | Quantitative, Descrete   | 2-Hour serum insulin          | Relevant  |
# | bmi          | Quantitative, Continuous | Body mass index               | Relevant  |
# | dpf          | Quantitative, Continuous | Diabetes pedigree function    | Relevant  |
# | age          | Quantitative, Descrete   | Age (years)                   | Relevant  |
# | diabetic     | Qualitative, Binary      | Class variable                | Target    |

# =============================================================================
# Data Injection
# =============================================================================
import pandas as pd
df = pd.read_csv('Diabeted_Ensemble.csv')

# rename columns names
df.columns=['preg', 'glucose', 'bp', 'skin_thick', 'ser_ins', 'bmi', 'dpf', 'age', 'diabetic']

# =============================================================================
# Data Cleaning
# =============================================================================
# Null values
df.isna().sum()
'''
preg          0
glucose       0
bp            0
skin_thick    0
ser_ins       0
bmi           0
dpf           0
age           0
diabetic      0
There are no Null Values in Dataset
'''

# Duplicate Values
df.duplicated().sum()
'''There are 0 duplicate values in dataset'''

# Wrong values in age
(df[df['age']<=0]).sum()
'''No Wrong values is age'''

# bmi
(df['bmi']<=0).sum()
'''the lowest BMI is 18.5 so we will reaplce that
with the Average BMI of calculated from column bmi'''
import numpy as np
avg_bmi = np.mean(df.bmi)
df.bmi = df['bmi'].apply(lambda x: avg_bmi if x<=0 else x)

(df['bmi']<=0).sum()
'''Now there are no wrong BMI present'''

# preg (>=1)
(df['preg']<0).sum()
'''No negative values'''

# glucose (>=40)
df[(df['glucose']<40)]
'''there are some rows having 0 glucose concentration
so we replace it average value of glucose column'''
avg_glucose = np.mean(df.glucose)
df.glucose = df['glucose'].apply(lambda x : avg_glucose if x<40 else x)

df[(df['glucose']<40)]
'''Now there are no values with less than
40 glucose concentration'''

# bp
(df['bp']<=0).sum()
'''there are 35 wrong values for Diatolic blood pressure'''
avg_bp = np.mean(df.bp)
df.bp = df['bp'].apply(lambda x : avg_bp if x<=0 else x)

(df['bp']<=0).sum()
'''Now there are no wrong values for Diatolic blood pressure'''

# dpf
'''
dpf means Daibetes pedegree function 
means how likelyhood probability of carring diabetes chromosome 
from the parent by genetics.
'''

# age
'''
where the age does not matter as per website information,
diabetics can be found in 4-5 weeks old babies.
'''

# diabetic
df['diabetic'].value_counts()
'''
NO     500
YES    268
there is no other value than labels, target columns is clean.
'''

# Whole data is clean.

# =============================================================================
# EDA (Exploratory Data Analysis)
# =============================================================================
import seaborn as sns
import matplotlib.pyplot as plt

df['preg'].describe()
# mean : 3.8450
# median : 3.0000
sns.distplot(df.preg)
'''right skewed'''
plt.boxplot(df.preg)
'''there are some outliers'''

df['glucose'].describe()
# mean : 121.68
# median : 117.00
sns.distplot(df.glucose)
'''slightly normal distributed'''
plt.boxplot(df.glucose)
'''No Outliers Present'''

df['bp'].describe()
# mean : 72.25
# median : 72.00
sns.distplot(df.bp)
'''normal distributed'''
plt.boxplot(df.bp)
'''there outliers present'''

df['skin_thick'].describe()
# mean : 20.53
# median : 23.00
sns.distplot(df.skin_thick)
'''slightly left skewed'''
plt.boxplot(df.skin_thick)
'''there is only one outlier'''

df['ser_ins'].describe()
# mean : 79.79
# median : 30.50
sns.distplot(df.ser_ins)
'''highly right skewed'''
plt.boxplot(df.ser_ins)
'''there are lot of outliers at right side (upper side)'''

df['bmi'].describe()
# mean : 32.45
# median : 32.00
sns.distplot(df.bmi)
'''nearly normal distributed'''
plt.boxplot(df.bmi)
'''outliers are present at right side (upper side)'''

df['dpf'].describe()
# mean : 0.471
# median : 0.372
sns.distplot(df.dpf)
'''right skewed'''
plt.boxplot(df.dpf)
'''lots of outliers are present at right side (upper side)'''

df['age'].describe()
# mean : 33.24
# median : 29.00
sns.distplot(df.age)
'''right skewed'''
plt.boxplot(df.age)
'''there are outliers present at right side (upper side)'''

# | Left Skewed | Right Skewed | Outliers   |
# |-------------|--------------|------------|
# | skin_thick  | preg         | preg       |
# |             | ser_ins      | bp         |
# |             | dpf          | skin_thick |
# |             | age          | ser_ins    |
# |             |              | bmi        |
# |             |              | dpf        |
# |             |              | age        |

# =============================================================================
# Data Preprocessing
# =============================================================================
## Remove Outliers
from feature_engine.outliers import Winsorizer

winsor = Winsorizer(capping_method='iqr',
                   fold=1.5,
                   tail='both')

new_df = winsor.fit_transform(df)

# check outliers
plt.boxplot(new_df.preg)
plt.boxplot(new_df.skin_thick)
'''now there is no outliers present'''

## Remove Left Skewness
from scipy import stats
for col in ['skin_thick']:
    if all(new_df[col] > 0):
        new_df[col], _ = stats.boxcox(new_df[col], alpha=0.001)

# check skewness again
df['skin_thick'].describe()
new_df['skin_thick'].describe()

## Remove Right Skewness
import numpy as np
for col in ['preg', 'ser_ins', 'dpf', 'age']:
    new_df[col] = np.log1p(new_df[col])
    
# check skewness again
df['preg'].describe()
new_df['preg'].describe()

## Labeling Outcomes (Target Columns)
from sklearn.preprocessing import LabelEncoder

lb = LabelEncoder()

new_df['diabetic'] = lb.fit_transform(df['diabetic'])
new_df.diabetic

## Normalization
def normalization(x):
    return (x-x.min())/(x.max()-x.min())

norm_df = new_df.apply(normalization)
norm_df

# =============================================================================
# Bagging Model Training
# =============================================================================

## Use of GridSearcCV
from sklearn.model_selection import train_test_split, GridSearchCV

X = norm_df.drop('diabetic', axis=1)
y = norm_df['diabetic']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    random_state=42,
    test_size=0.2
    )

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

classifier1 = DecisionTreeClassifier()
classifier2 = RandomForestClassifier()

from sklearn.ensemble import BaggingClassifier

bagging = BaggingClassifier(estimator=classifier1)

grid_para = {
    'max_samples' : [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
    'n_estimators' : [300, 500, 800, 1000, 1500, 2000],
    'bootstrap' : [True, False],
    'max_features' : [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0, 19.0, 21.0]
    }

grid_search = GridSearchCV(estimator = bagging, param_grid=grid_para)
grid_search.fit(X_train, y_train)

grid_search.best_score_
# 0.77
grid_search.best_params_
# {'bootstrap': True,
#  'max_features': 1.0,
#  'max_samples': 1.0,
#  'n_estimators': 800}


final_bagging = BaggingClassifier(
    bootstrap=True,
    max_features=1.0,
    max_samples=1.0,
    n_estimators=800
    )

final_bagging.fit(X_train, y_train)

# =============================================================================
# Model Evaluation
# =============================================================================
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

train_pred = final_bagging.predict(X_train)
test_pred = final_bagging.predict(X_test)

train_score = accuracy_score(train_pred, y_train)
test_score = accuracy_score(test_pred, y_test)

print(f"Training Score : {train_score}\nTesting Score : {test_score}")
# Training Score : 1.0
# Testing Score : 0.7532467532467533

# =============================================================================
# AdaBoost Model Training
# =============================================================================
import warnings
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
warnings.filterwarnings('ignore')

ada_model = AdaBoostClassifier(n_estimators=800, learning_rate=0.1)
ada_model.fit(X_train, y_train)

ada_train_accuracy = accuracy_score(ada_model.predict(X_train), y_train)
ada_test_accuracy = accuracy_score(ada_model.predict(X_test), y_test)

print(f"AdaBoost Train Accuracy : {ada_train_accuracy:.2f}\nAdaBoost Test Accuracy : {ada_test_accuracy:.2f}")
# AdaBoost Train Accuracy : 0.82
# AdaBoost Test Accuracy : 0.74

# resample Data
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)

X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

## AdaBoost with DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
model = DecisionTreeClassifier()
model2 = LogisticRegression()

ada_decisiontree = AdaBoostClassifier(n_estimators=800, estimator=model2,
                                      learning_rate=0.1)

ada_decisiontree.fit(X_resampled, y_resampled)

ada_decision_train_score = accuracy_score(ada_decisiontree.predict(X_train), y_train)
ada_decision_test_score = accuracy_score(ada_decisiontree.predict(X_test), y_test)

print(f"AdaBoost With Decision tree Train Score : {ada_decision_train_score:.2f}")
print(f"AdaBoost With Decision tree Test Score : {ada_decision_test_score:.2f}")
# AdaBoost With Decision tree Train Score : 0.76
# AdaBoost With Decision tree Test Score : 0.68

# =============================================================================
# Gradient Boosting
# =============================================================================
from sklearn.ensemble import GradientBoostingClassifier

grad_boost = GradientBoostingClassifier()
grad_boost.fit(X_resampled, y_resampled)

# Model Evaluation
from sklearn.metrics import accuracy_score
grad_boost_train_score = accuracy_score(grad_boost.predict(X_train), y_train)
grad_boost_test_score = accuracy_score(grad_boost.predict(X_test), y_test)

print(f"GradientBoostingClassifier Train Score : {grad_boost_train_score:.2f}")
print(f"GradientBoostingClassifier Test Score : {grad_boost_test_score:.2f}")
# GradientBoostingClassifier Train Score : 0.91
# GradientBoostingClassifier Test Score : 0.72

# GradientBoosting with Hyper Parameter with GridSearchCV
from sklearn.model_selection  import GridSearchCV

model = GradientBoostingClassifier()
parameters={
    'learning_rate' : [0.01, 0.02],
    'n_estimators' : [800, 1000],
    'max_depth' : [3, 5]
    }

grid_search = GridSearchCV(estimator=model, param_grid=parameters, cv=5, scoring='accuracy')

grid_search.fit(X_resampled, y_resampled)

grid_search.best_score_
# 0.81

grid_search.best_params_
# {'learning_rate': 0.02, 'max_depth': 5, 'n_estimators': 800}

# =============================================================================
# Stacking Technique
# =============================================================================
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.linear_model import LogisticRegression

from mlxtend.classifier import StackingCVClassifier

weak1 = RandomForestClassifier(random_state=1)
weak2 = KNeighborsClassifier(n_neighbors=1)
weak3 = GaussianNB()

meta1 = LogisticRegression()

stackclf = StackingCVClassifier(classifiers = [weak1, weak2, weak3], meta_classifier=meta1)

from sklearn.model_selection import cross_val_score

score = cross_val_score(stackclf, X_resampled, y_resampled, scoring='accuracy')

score.mean()
# 0.83

stackclf.fit(X_resampled, y_resampled)

train_pred_stackclf = stackclf.predict(X_resampled)
test_pred_stackclf = stackclf.predict(X_test)

from sklearn.metrics import accuracy_score

stackclf_train_score = accuracy_score(train_pred_stackclf, y_resampled)
stackclf_test_score = accuracy_score(test_pred_stackclf, y_test)

print(f"Training Score : {stackclf_train_score:.2f}")
print(f"Testing Score : {stackclf_test_score:.2f}")

# Training Score : 1.00
# Testing Score : 0.74

# =============================================================================
# Voting Technique
# =============================================================================
from sklearn.ensemble import VotingClassifier

from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression

clf1 = LogisticRegression()
clf2 = RandomForestClassifier(random_state=1)
clf3 = GaussianNB()

labels = ["logistic regression", "Random Forest Model", "Naive Bayes Model"]


soft_voting = VotingClassifier(estimators=[(labels[0], clf1),
                                               (labels[1], clf2),
                                               (labels[2], clf3)],
                                               voting='soft'
                                               )


hard_voting = VotingClassifier(estimators=[(labels[0], clf1),
                                               (labels[1], clf2),
                                               (labels[2], clf3)],
                                               voting='hard'
                                               )

from sklearn.model_selection import cross_val_score

soft_voting_score = cross_val_score(soft_voting, X_resampled, y_resampled, cv=5, scoring='accuracy')
hard_voting_score = cross_val_score(hard_voting, X_resampled, y_resampled, cv=5, scoring='accuracy')

print(f"Soft Voting Score : {soft_voting_score.mean()}")
# for label, voting_clf in zip(['soft voting', 'hard voting'], [soft_voting, hard_voting]):
#     score = cross_val_score(voting_clf, X_resampled, y_resampled, cv=5, scoring='accuracy')
#     print(f"{label} : {score.mean()}")
