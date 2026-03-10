# -*- coding: utf-8 -*-


# %%

import matplotlib.pyplot as plt
import pandas 
import numpy
import seaborn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# %%

lakes_data = pandas.read_csv('https://pasta.lternet.edu/package/data/eml/edi/176/5/a696f1558c5675067871112d03e9e00d')
lakes_data

# %%

lakes_data.head()

print(f'Dataset contains {lakes_data.shape[0]} rows and {lakes_data.shape[1]} columns.')

lakes_data.info()

# Each row of the dataset is a unique entry, with a column for each characteristic recorded. 


# %%

lakes_data.dtypes

# The majority of columns are numeric, so there is no need to process these further right now. 
# Several of them are categoric ('object') types. 
#T hese will require processing later into a form that the model can ingest.


# %%
lakes_data.isna().sum()

# There are quite a lot of null values, in multiple columns. 
# In general, these might not be a big issue - we don't even know if we'll use that data yet, 
# but there are null values in Chlorophylla_ugL which is the variable we want to predict. We will probably have to drop these entries from our dataset.

lakes_data[lakes_data.Chlorophylla_ugL.isna()]
# %%
(lakes_data.groupby("Lake_ID").size() == 1).all()
"""
The measurements are independent.
"""
# %%
(lakes_data.groupby("LakeName").size() == 1).all() 
"""
There is one or more repeated observation with the same lake name
"""
lakes_count = lakes_data.groupby("LakeName").size() 
lakes_count[lakes_count > 1]

lakes_data[lakes_data.LakeName == 'Scharmutzelsee']
"""
There's two sets of measurements for Lake Scharmutzelsee, taken at two different times, in two different locations and by different labs. .
The entries can be kept.
"""
# %%
lakes_data.min()
"""
No negative values misplaced. 
"""

# %%
lakes_data.groupby("Country").size().sort_values().plot.bar(title='Which countries did measurements come from?',
                                            figsize=[14,4])
lakes_data.groupby("Date").size().plot(title='When were measurements taken?',
                                     figsize=[14,4])

lakes_data.plot.scatter('Longitude', 'Latitude', c='Chlorophylla_ugL', cmap='Greens',
                       title='Where are these lakes?', figsize=[10,8])
lakes_data.Chlorophylla_ugL.plot.hist(bins=100, figsize=[14,4],
                                    title='Histogram of Chlorophylla_ugL values')
"""
Our target variable has very few examples of higher values. In cases like this, we might have better modelling success if we log transform our target variable.
"""


# %%

numpy.log(lakes_data.Chlorophylla_ugL+ 1).plot.hist(bins=100, figsize=[14,4],
                                    title='Histogram of the log-transformed Chlorophylla_ugL values')

"""
Now we will check the correlation of the input variables. In general, if two features are highly correlated, one of them should be removed.
"""

# %%

numeric_data = lakes_data.select_dtypes(include='number')

seaborn.heatmap(numeric_data.corr(),
            cmap='vlag',
            center=0,
            square=True,
            linewidths=.5, 
            cbar_kws={"shrink": .5})
# %%

seaborn.pairplot(lakes_data[['Latitude', 'Longitude', 'SamplingDepth_m', 'Chlorophylla_ugL']],
             hue='Chlorophylla_ugL', palette='flare')

# %%
"""
Preprocessing
"""
lakes_data.MC_LF_ugL.plot(title='MC_LF_ugL')
"""
We saw from the correlation plot we made earlier that MC_LF_ugL contains no information, so we can check that, and then remove the feature.
"""
# %%
lakes_data = lakes_data.drop(columns='MC_LF_ugL')
# %%
"""
We will also drop the rows where our target variable has NaN values.
"""

lakes_data = lakes_data.dropna(subset = "Chlorophylla_ugL" )

lakes_data.columns[lakes_data.dtypes=='object']
# %%
lakes_data['DOY'] = pandas.to_datetime(lakes_data.Date).dt.dayofyear
lakes_data = lakes_data.drop(columns='Date')

# %%
"""
One-hot encoding
"""
pandas.get_dummies(lakes_data.LabName).head()

# %%
"""
Preparing for model evaluation: Splitting into test and train datasets

80 - 20 split for our training and test sets: 80% of the datapoints will be used to train the model
"""
train, test = train_test_split(lakes_data, test_size=0.2, random_state=27) # set a random_state, so that it's reproducible.

print(f'Training set contains {len(train)} rows, test set contains {len(test)}.')

# %%
enc = OneHotEncoder(handle_unknown='ignore')
# handle_unknown='ignore': any new categories found in test set will be ignored.

# Fit the transformer only on the training set.
enc.fit(train[['Country']])

enc.categories_
# %%
# Use the fitted transformer on both training and test set.
train_countries = enc.transform(train[['Country']])
test_countries = enc.transform(test[['Country']])
train = train.drop(columns=['Country', 'LabName', 'LakeName'])
test = test.drop(columns=['Country', 'LabName', 'LakeName'])
"""
Since we have already got latitude and longitude which represents location. And as we saw earlier, only four countries were represented more than 20 times in the dataset. It is unlikely those (non-deep-learning) models will learn useful patterns from very sparse columns.
"""
# %%
"""
We will restrict our model to a smaller set of features, to create a more usable model.
"""
cols = ['DOY', 'Latitude', 'Longitude',     
        'Altitude_m', 'MaximumDepth_m', 'MeanDepth_m',     
        'SecchiDepth_m', 'SamplingDepth_m', 'ThermoclineDepth_m',     
        'SurfaceTemperature_C', 'EpilimneticTemperature_C',     
        'TP_mgL', 'TN_mgL', 'NO3NO2_mgL', 'NH3_mgL', 'PO4_ugL',     
        'Chlorophylla_ugL']
train = train[cols]
test = test[cols]

# %%
!mkdir 'data'
# %%

train.to_csv('data/py_train.csv', index=False)
test.to_csv('data/py_test.csv', index=False)

# %%
"""
Create a baseline model

To get an idea of how good/bad your models are, create a very simple baseline model to use for comparison. This could be for example, the mean or median of all target variable values (in the training set!).
"""
print(f'Median of all Chlorophylla_ugL values in the training set is {train.Chlorophylla_ugL.median():.2f}.')
#Median of all Chlorophylla_ugL values in the training set is 7.56.

# %%
y_test = test.Chlorophylla_ugL
y_pred = [train.Chlorophylla_ugL.median()] * len(y_test)
# %%
print(f'Baseline R2: {r2_score(y_test, y_pred):.2f}')
print(f'Baseline MAE: {mean_absolute_error(y_test, y_pred):.2f}')
print(f'Baseline RMSE: {numpy.sqrt(mean_squared_error(y_test, y_pred)):.2f}')











