# -*- coding: utf-8 -*-
"""
Created on Fri Aug 15 23:43:41 2025

@author: vishal
"""

# =============================================================================
# Business Problem
# =============================================================================
'''
Data privacy is always an important factor to safeguard their customers' 
details. For this, password strength is an important metric to track. Build an 
ensemble model to classify the user’s password strength.
'''
# Business Objective
'''
Convert character to sparse matrix
'''
# Business Constraint
'''
Covert perfect sparse matrix
'''

# =============================================================================
# Data Injection
# =============================================================================
import pandas as pd
data = pd.read_excel('Ensemble_Password_Strength.xlsx')
data.head()

# =============================================================================
# Data Dictionary
# =============================================================================
data.columns=['char', 'strength']
'''
| Feature Name | Type                 | Discription                       | Relevance |
|--------------|----------------------|-----------------------------------|-----------|
| char         | Qualitative, Nominal | character permutation in password | relevant  |
| strength     | Qualitative, Binary  | character are strong or not       | relevant  |
'''

# =============================================================================
# Data Cleaning
# =============================================================================
# Null values 
data.isna().sum()
'''No null values'''

# Duplicate values
data.duplicated().sum()
'''0 duplicate value'''

# =============================================================================
# EDA (Exploratory Data Analysis)
# =============================================================================
import seaborn as sns
from collections import Counter

Counter(data.strength)
data['strength'].value_counts().plot(kind='pie')

# =============================================================================
# Data Preprocessing
# =============================================================================
# labeling
from sklearn.preprocessing import LabelEncoder
lb = LabelEncoder()

from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(1, 3))  

print(vectorizer.fit_transform(data.char))
