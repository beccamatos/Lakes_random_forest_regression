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
# These will require processing later into a form that the model can ingest.


# %%
lakes_data.isna().sum()

# There are quite a lot of null values, in multiple columns. 
# In general, these might not be a big issue - we don't even know if we'll use that data yet, 
# but there are null values in Chlorophylla_ugL which is the variable we want to predict. We will probably have to drop these entries from our dataset.

lakes_data[lakes_data.Chlorophylla_ugL.isna()]
# %%
(lakes_data.groupby("Lake_ID").size() == 1).all()

# The measurements are independent.

# %%
(lakes_data.groupby("LakeName").size() == 1).all() 

# There is one or more repeated observation with the same lake name

lakes_count = lakes_data.groupby("LakeName").size() 
lakes_count[lakes_count > 1]

lakes_data[lakes_data.LakeName == 'Scharmutzelsee']

# There's two sets of measurements for Lake Scharmutzelsee, taken at two different times, in two different locations and by different labs. .
# The entries can be kept.

# %%
lakes_data.min()

# No negative values misplaced. 


# %%
lakes_data.groupby("Country").size().sort_values().plot.bar(title='Which countries did measurements come from?',
                                            figsize=[14,4])
lakes_data.groupby("Date").size().plot(title='When were measurements taken?',
                                     figsize=[14,4])

lakes_data.plot.scatter('Longitude', 'Latitude', c='Chlorophylla_ugL', cmap='Greens',
                       title='Where are these lakes?', figsize=[10,8])
lakes_data.Chlorophylla_ugL.plot.hist(bins=100, figsize=[14,4],
                                    title='Histogram of Chlorophylla_ugL values')

# Our target variable has very few examples of higher values. In cases like this, we might have better modelling success if we log transform our target variable.



# %%

numpy.log(lakes_data.Chlorophylla_ugL+ 1).plot.hist(bins=100, figsize=[14,4],
                                    title='Histogram of the log-transformed Chlorophylla_ugL values')


# Now we will check the correlation of the input variables. In general, if two features are highly correlated, one of them should be removed.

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

# Preprocessing

lakes_data.MC_LF_ugL.plot(title='MC_LF_ugL')

# We saw from the correlation plot we made earlier that MC_LF_ugL contains no information, so we can check that, and then remove the feature.

# %%
lakes_data = lakes_data.drop(columns='MC_LF_ugL')
# %%

# We will also drop the rows where our target variable has NaN values.


lakes_data = lakes_data.dropna(subset = "Chlorophylla_ugL" )

lakes_data.columns[lakes_data.dtypes=='object']
# %%
lakes_data['DOY'] = pandas.to_datetime(lakes_data.Date).dt.dayofyear
lakes_data = lakes_data.drop(columns='Date')

# %%

# One-hot encoding

pandas.get_dummies(lakes_data.LabName).head()

# %%

# Preparing for model evaluation: Splitting into test and train datasets

# 80 - 20 split for our training and test sets: 80% of the datapoints will be used to train the model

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

# Since we have already got latitude and longitude which represents location. And as we saw earlier, only four countries were represented more than 20 times in the dataset. It is unlikely those (non-deep-learning) models will learn useful patterns from very sparse columns.

# %%

# We will restrict our model to a smaller set of features, to create a more usable model.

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

# Create a baseline model

# To get an idea of how good/bad your models are, create a very simple baseline model to use for comparison. This could be for example, the mean or median of all target variable values (in the training set!).

print(f'Median of all Chlorophylla_ugL values in the training set is {train.Chlorophylla_ugL.median():.2f}.')
#Median of all Chlorophylla_ugL values in the training set is 7.56.

# %%
y_test = test.Chlorophylla_ugL
y_pred = [train.Chlorophylla_ugL.median()] * len(y_test)
# %%
print(f'Baseline R2: {r2_score(y_test, y_pred):.2f}')
print(f'Baseline MAE: {mean_absolute_error(y_test, y_pred):.2f}')
print(f'Baseline RMSE: {numpy.sqrt(mean_squared_error(y_test, y_pred)):.2f}')

# %%

# Pre processing

## For RF normalization or scaling is not a problem, since it is pretty flexible. But we have to deal with null values.


train.head()

# Checking null values per variable

(train.isna().sum()/len(train)).plot.bar(title='Fraction of rows containing null values', figsize=[10,4]);

# Since there is a lo of null values, if we exclude them we would miss a lot of data. So lets impute them.

# %%
# Inputing values with K Nearest Neighbours approach

# 1. Center and scale the data
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
scaler = StandardScaler()
scaler.fit(train)
scaled_train = scaler.transform(train)
imputer = KNNImputer(n_neighbors=2, weights="uniform")
imputer.fit(scaled_train)
imputed_train = imputer.transform(scaled_train)
imputed_train = pandas.DataFrame(imputed_train, columns=train.columns)

# %%
# Repeat the imputation to test set

test = pandas.read_csv('data/py_test.csv')
scaled_test = scaler.transform(test)
imputed_test = imputer.transform(scaled_test)
imputed_test = pandas.DataFrame(imputed_test, columns=test.columns)

# %%
X_train = imputed_train.drop(columns='Chlorophylla_ugL')
y_train = imputed_train.Chlorophylla_ugL
X_test = imputed_test.drop(columns='Chlorophylla_ugL')
y_test = imputed_test.Chlorophylla_ugL

# %%
# We also noticed when looking at the data that our target variable might be better predicted when log-transformed, so we can do this now also.

y_train = numpy.log(y_train + 1)
y_test = numpy.log(y_test + 1)

# %%
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(random_state=27) # code reproducible by setting the random_state.

# %%
# 5-fold cross-validation for evaluation.

from sklearn.model_selection import cross_validate, cross_val_predict
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

scoring = ['r2', 'neg_mean_absolute_error', 'neg_root_mean_squared_error']
scores = cross_validate(model, X_train, y_train, cv=5, scoring=scoring)

print(f'Average R2 coefficient: {scores["test_r2"].mean():.2f} with standard deviation {scores["test_r2"].std():.2f}.')

print(f'Average MAE: {scores["test_neg_mean_absolute_error"].mean():.2f} with standard deviation {scores["test_neg_mean_absolute_error"].std():.2f}.')

print(f'Average RMSE: {scores["test_neg_root_mean_squared_error"].mean():.2f} with standard deviation {scores["test_neg_root_mean_squared_error"].std():.2f}.')

y_pred = cross_val_predict(model, X_train, y_train, cv=5)

plt.figure(figsize=(8,8))
plt.scatter(y_train, y_pred)
plt.xlabel("True value")
plt.ylabel("Predicted value");

# %%
# Feature selection

# Removing non useful feature to improve our performance.

model.fit(X_train, y_train)

pandas.Series(model.feature_importances_, index=X_train.columns).plot.bar(figsize=[14,4],
                                                yerr=numpy.std([tree.feature_importances_ for tree in model.estimators_], axis=0),
                                                title='Impurity-based feature importances');

# Impurity-based feature importance essentially considers a predictor more important when it occurs higher up in the decision trees that make up the forest, and when it achieves a higher decrease in impurity (the random forest loss function).

# However, predictors higher up in trees are not necessarily more important. Impurity-based feature importance scores are known to be biased towards feature variables with more unique values (i.e., of higher cardinality). In a notebook in the classification session, we will observe the bias of impurity-based feature importance through a demonstration.

# A more rigorous way to calculate feature importance is to use permutation importance. This calculates the loss in model performance when each predictor in turn has its values randomly shuffled (permuted).
# %%
from sklearn.inspection import permutation_importance
permutation_importances = permutation_importance(model, X_train, y_train, n_repeats=5, random_state=27)

pandas.Series(permutation_importances.importances_mean, index=X_train.columns).plot.bar(figsize=[14,4],
                                                yerr=permutation_importances.importances_std,
                                                title='Permutation feature importances');
#A drawback of permutation importances is that when, for example, two predictors are highly correlated, permutation importance will consider them both unimportant. We know that we have some correlation in our predictors, so this could be the case here.

#Another way to select features is to use a feature selection algorithm which trains multiple models on certain subsets of the predictors, and selects the one with the best performance. There are many ways to do this!

#A common one is RFE, or recursive feature elimination, which removes features at each step based on the model impurity feature importances. We will use RFECV, which performs RFE using cross-validation over the whole training set.
# %%
from sklearn.feature_selection import RFECV

selector = RFECV(model, step=1, cv=5) # removes 1 feature at a time.

selector = selector.fit(X_train, y_train)

print(f'Predictors to keep: {list(X_train.columns[selector.support_])}.')

print(f'Predictors to discard: {list(X_train.columns[~selector.support_])}.')

rfe_scores = cross_validate(selector, X_train, y_train, cv=5, scoring=scoring)

print(f'Average R2 coefficient: {rfe_scores["test_r2"].mean():.2f} with standard deviation {rfe_scores["test_r2"].std():.2f}.')

print(f'Average MAE: {rfe_scores["test_neg_mean_absolute_error"].mean():.2f} with standard deviation {rfe_scores["test_neg_mean_absolute_error"].std():.2f}.')

print(f'Average RMSE: {rfe_scores["test_neg_root_mean_squared_error"].mean():.2f} with standard deviation {rfe_scores["test_neg_root_mean_squared_error"].std():.2f}.')

rfe_y_pred = cross_val_predict(selector, X_train, y_train, cv=5)

plt.figure(figsize=(8,8))
plt.scatter(y_train, rfe_y_pred)
plt.xlabel("True value")
plt.ylabel("Predicted value");

#Another way to do feature selection is SFS, or sequential feature selection. This comes in two varieties; forward or backward.

#In forward SFS, we start with zero predictors, and then find the one predictor that gives the highest performance when the model is trained with it. Then, we start with that one predictor, and find the second predictor that gives the highest performance when the model is trained with the two predictors...and so on. The algorithm finishes either when there is no increase in performance, or when a certain number of predictors is reached.

#It's not very efficient - we might need to train up to 0.5x(x-1) models, where x is the number of predictors.

#Backward SFS is similar, except we start with all predictors, and remove one at each step. This is even slower, as the models trained at each step are much larger.
# %%
from sklearn.feature_selection import SequentialFeatureSelector
sfs = SequentialFeatureSelector(model, direction='forward', cv=5)
sfs.fit(X_train, y_train) # This will take a while to run!

print(f'Predictors to keep: {list(X_train.columns[sfs.get_support()])}.')

print(f'Predictors to discard: {list(X_train.columns[~sfs.get_support()])}.')

reduced_X_train = sfs.transform(X_train)
reduced_X_test = sfs.transform(X_test)

sfs_scores = cross_validate(model, reduced_X_train, y_train, cv=5, scoring=scoring)

print(f'Average R2 coefficient: {sfs_scores["test_r2"].mean():.2f} with standard deviation {sfs_scores["test_r2"].std():.2f}.')

print(f'Average MAE: {sfs_scores["test_neg_mean_absolute_error"].mean():.2f} with standard deviation {sfs_scores["test_neg_mean_absolute_error"].std():.2f}.')

print(f'Average RMSE: {sfs_scores["test_neg_root_mean_squared_error"].mean():.2f} with standard deviation {sfs_scores["test_neg_root_mean_squared_error"].std():.2f}.')

sfs_y_pred = cross_val_predict(model, reduced_X_train, y_train, cv=5)

plt.figure(figsize=(8,8))
plt.scatter(y_train, sfs_y_pred)
plt.xlabel("True value")
plt.ylabel("Predicted value");

# %%
# Hyperparameter tuning

from sklearn.model_selection import GridSearchCV

# Define possible values for each parameter
# %%
parameters = {'n_estimators': [10, 50, 100, 150], # the number of trees in the forest
              'max_features': [3, 'sqrt', 'auto'], # how many features to consider when splitting
              'max_depth' : [5, 10, 15, 20, 30], # maximum depth of each tree
              }
# %%
# Run grid search
grid_search = GridSearchCV(estimator=model, param_grid=parameters, cv=5, n_jobs=-2,
                           scoring='neg_mean_absolute_error', verbose=2)
# %%
grid_search.fit(reduced_X_train, y_train)
# %%

grid_search.best_params_
grid_search.best_score_
# %%
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint

parameters = {'n_estimators': randint(10, 200), # the number of trees in the forest
              'max_features': randint(2, 8), # how many features to consider when splitting
              'max_depth' : randint(5, 50), # maximum depth of each tree
              }

random_search = RandomizedSearchCV(estimator=model, param_distributions=parameters, cv=5, n_jobs=-2,
                           scoring='neg_mean_absolute_error', verbose=2,
                           n_iter=200) # how many combinations to try.
random_search.fit(reduced_X_train, y_train)


random_search.best_params_

random_search.best_score_
model = random_search.best_estimator_

tuned_scores = cross_validate(model, reduced_X_train, y_train, cv=5, scoring=scoring)

print(f'Average R2 coefficient: {tuned_scores["test_r2"].mean():.2f} with standard deviation {tuned_scores["test_r2"].std():.2f}.')

print(f'Average MAE: {tuned_scores["test_neg_mean_absolute_error"].mean():.2f} with standard deviation {tuned_scores["test_neg_mean_absolute_error"].std():.2f}.')

print(f'Average RMSE: {tuned_scores["test_neg_root_mean_squared_error"].mean():.2f} with standard deviation {tuned_scores["test_neg_root_mean_squared_error"].std():.2f}.')

tuned_y_pred = cross_val_predict(model, reduced_X_train, y_train, cv=5)

plt.figure(figsize=(8,8))
plt.scatter(y_train, tuned_y_pred)
plt.xlabel("True value")
plt.ylabel("Predicted value");

# How much did it improve?

# Put all the scores in one dataframe:
all_scores = []
for name, scores in zip(['original', 'rfe', 'sfs', 'tuned'],[scores, rfe_scores, sfs_scores, tuned_scores]):
    score_data = pandas.DataFrame(scores).drop(columns=['fit_time', 'score_time']).rename(
    columns={'test_r2': 'r2',
             'test_neg_mean_absolute_error' : 'MAE',
             'test_neg_root_mean_squared_error' : 'RMSE'}).join(pandas.Series(data=[name]*5, name='model'))
    all_scores.append(score_data)
all_scores = pandas.concat(all_scores)

all_scores.groupby('model').mean().T.abs().plot.bar(yerr=all_scores.groupby('model').std().T.abs(),
                                              figsize=[10,6], title='Performance for all our models');


#  The model has improved in terms of absolute error (MAE, RMSE), but we are still explaining around the same amount of variance.

# Where did it model perform badly?

(tuned_y_pred - y_train).plot.hist(bins=100, figsize=[10,3],
                                  title = 'Histogram of prediction errors');


train['error'] = (tuned_y_pred - y_train).abs()

train.corr()['error'].abs().sort_values().tail(8)

train.plot.scatter(x='SamplingDepth_m', y='EpilimneticTemperature_C', c='error', figsize=[8,6]);

# It looks like our model performs worse where e.g. the sampling depth is smaller, where the Epilimnetic temperature is higher, and where the target value Chlorophylla is higher. If we could go back and make more measurements to add to our dataset, we could prioritise taking samples in these areas.

# We can also compare distributions of features where error was high (top 25% absolute error) or not.
potential_features = train.corr()['error'].abs().sort_values().tail(10)[:-1].index.values

for feature in potential_features:
    fig, ax = plt.subplots()
    train.groupby(train.error > train.error.quantile(0.75))[feature].plot.hist(bins=20, 
                                                                               alpha=0.7, 
                                                                               legend=True, 
                                                                               density=True, 
                                                                               ax=ax, title=feature);
# Evaluating the final model
final_y_pred = model.predict(reduced_X_test)

print(f'Final R2: {r2_score(y_test, final_y_pred):.2f}')
print(f'Final MAE: {mean_absolute_error(y_test, final_y_pred):.2f}')
print(f'Final RMSE: {mean_squared_error(y_test, final_y_pred, squared=False):.2f}')

plt.figure(figsize=(8,8))
plt.scatter(y_test, final_y_pred)
plt.xlabel("True value")
plt.ylabel("Predicted value");


# The performance is in line with the scores we got on the training set, so we can be pretty confident that our model has not overfit.

# %%
# Inspecting our trained model:

pandas.Series(model.feature_importances_, index=X_train.columns[sfs.get_support()]).plot.bar(figsize=[14,4],
                                                yerr=numpy.std([tree.feature_importances_ for tree in model.estimators_], axis=0),
                                                title='Impurity-based feature importances');

# %%
from sklearn import tree

print(f'There are {len(model.estimators_)} trees in our forest.')

tree_nodes = numpy.array([model.estimators_[i].tree_.node_count for i in range(len(model.estimators_))])

print(f'On average, each tree has {tree_nodes.mean():.1f} nodes. The smallest tree has {tree_nodes.min()}.')

features = X_train.columns[sfs.get_support()]

tree.plot_tree(model.estimators_[numpy.argmin(tree_nodes)],
               feature_names = features, 
               filled = True);




