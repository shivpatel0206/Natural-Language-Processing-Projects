from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn import tree
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt

# Scikit-Learn provides many popular datasets. The breast cancer wisconsin dataset is one of them.
# Fetch the breast cancer wisconsin dataset.
X, y = datasets.load_breast_cancer(return_X_y=True)

# Check how many instances we have in the dataset, and how many features describe these instances.
print("There are", X.shape[0], "instances described by", X.shape[1], "features.")

# Create a training and test set such that the test set has 40% of the instances
# from the complete dataset, and the training set has 60%, using the holdout method.
# Ensure approximately the same percentage of instances of each target class in the sets.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)

# Create a decision tree classifier. Train the classifier using the training dataset.
# Use the entropy criterion and ensure that nodes with less than 6 training instances are not further split.
clf = DecisionTreeClassifier(criterion='entropy', min_samples_split=6)
clf.fit(X_train, y_train)

# Apply the decision tree to classify the test data.
predC = clf.predict(X_test)

# Compute the accuracy of the classifier on the test data.
accuracy = accuracy_score(y_test, predC)
print('The accuracy of the classifier is', accuracy)

# Visualize the tree created. Set the font size to 12.
plt.figure(figsize=(20, 10))
_ = tree.plot_tree(clf, filled=True, feature_names=datasets.load_breast_cancer().feature_names, class_names=datasets.load_breast_cancer().target_names, fontsize=12)
plt.show()



# PART 2.1
# Visualize the training and test error as a function of the maximum depth of the decision tree
# Initialize empty lists to save training and testing accuracies
trainAccuracy = []
testAccuracy = []

# Use the range function to create different depth options, ranging from 1 to 15 for the decision trees
depthOptions = range(1, 16)

for depth in depthOptions:

    cltree = DecisionTreeClassifier(criterion='entropy', min_samples_split=6, max_depth=depth)

    cltree.fit(X_train, y_train)

    y_predTrain = cltree.predict(X_train)

    y_predTest = cltree.predict(X_test)

    trainAccuracy.append(accuracy_score(y_train, y_predTrain))

    testAccuracy.append(accuracy_score(y_test, y_predTest))

# Plot of training and test accuracies vs tree depths (use different markers and colors)
plt.plot(depthOptions, trainAccuracy, marker='o', color='blue', label='Training Accuracy')
plt.plot(depthOptions, testAccuracy, marker='s', color='red', label='Test Accuracy')

# Add legend for the training and testing accuracies
plt.legend(['Training Accuracy', 'Test Accuracy'])

# Name the horizontal axis 'Tree Depth'
plt.xlabel('Tree Depth')

# Name the vertical axis 'Classifier Accuracy'
plt.ylabel('Classifier Accuracy')

# Show the plot
plt.show()

# Answer the following blanks:

"""
According to the test error, the best model to select is when the maximum depth is equal to 3, approximately.
But, we should not use the hyperparameters of our model using the test data, because doing so would lead to overfitting and bias. 
It would result in selecting a model that performs well on the test data but might generalize poorly to new, unseen data.
"""


# PART 2.2

# Use sklearn's GridSearchCV function to perform an exhaustive search to find the best tree depth
# and the minimum number of samples to split a node

# Define the parameters to be optimized: max depth of the tree and min samples to split a node
parameters = {
    'max_depth': range(1, 16),
    'min_samples_split': range(2, 10)
}

# We will still grow a decision tree classifier by measuring the quality of a split using the entropy criteria.
clf = GridSearchCV(DecisionTreeClassifier(criterion='entropy'), param_grid=parameters, cv=10, n_jobs=-1)

# Fit the model using the training data
clf.fit(X_train, y_train)

# Get the best decision tree model from the grid search
tree_model = clf.best_estimator_

# Print the best hyperparameters
print("The maximum depth of the tree is", tree_model.max_depth,
      'and the minimum number of samples required to split a node is', tree_model.min_samples_split)

plt.figure(figsize=(20, 10))
_ = tree.plot_tree(tree_model, filled=True, feature_names=datasets.load_breast_cancer().feature_names,
                   class_names=datasets.load_breast_cancer().target_names, fontsize=12)
plt.show()

# Fill out the following blank:

"""
This method for tuning the hyperparameters of our model is acceptable, because it systematically searches 
across all combinations of the specified parameters and uses cross-validation to evaluate performance, 
helping avoid overfitting to the training set.
"""

# Explain what tenfold Stratified cross-validation is:

"""
Tenfold Stratified cross-validation is a method where the dataset is split into 10 equal-sized subsets/folds.
For each fold, the model is trained on 9 of the folds and tested on the remaining one. This process is repeated 
10 times, with each fold used as the test set exactly once. Stratification ensures that each fold has 
approximately the same proportion of classes as the original dataset, which is important in imbalanced datasets.
"""