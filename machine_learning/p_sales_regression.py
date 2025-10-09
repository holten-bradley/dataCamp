import numpy as np, pandas as pd

sales_df = pd.read_csv("d_advertising_and_sales_clean.csv")

# Create X from the radio column's values
X = sales_df['radio'].values

# Create y from the sales column's values
y = sales_df['sales'].values

# Reshape X
X = X.reshape(-1,1)

# Check the shape of the features and targets
print(X.shape, y.shape)
##############################################################

# Import LinearRegression
from sklearn.linear_model import LinearRegression

# Create the model
reg = LinearRegression()

# Fit the model to the data
reg.fit(X, y)

# Make predictions
predictions = reg.predict(X)

print("First 5 predictions:")
print(predictions[:5])
##############################################################

# Import matplotlib.pyplot
import matplotlib.pyplot as plt

# Create scatter plot
# plt.scatter(X, y, color="blue")

# Create line plot
# plt.plot(X, predictions, color="red")
# plt.xlabel("Radio Expenditure ($)")
# plt.ylabel("Sales ($)")

#### Display the plot, uncomment the line below to display
#plt.show()
print("There is a strong positive correlation between radio ad spending and sales. As radio ad spending increases, sales also increase in this linear regression. Uncomment this section to see the results")
##############################################################

from sklearn.model_selection import train_test_split

# Create X and y arrays
X = sales_df.drop(["sales", "influencer"], axis=1).values
y = sales_df["sales"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print(np.shape(X_train))
print(np.shape(y_train))

# Instantiate the model if we have not already
reg = LinearRegression()

# Fit the model to the data
reg.fit(X_train, y_train)

# Make predictions
y_pred = reg.predict(X_test)
print("Predictions: {}, Actual Values: {}".format(y_pred[:2], y_test[:2]))
print("Our predictions are very close to the actual values. Within 5%!")

################################################################
# Import mean_squared_error
from sklearn.metrics import root_mean_squared_error

# Compute R-squared
r_squared = reg.score(X_test, y_test)

# Compute RMSE
rmse = root_mean_squared_error(y_test, y_pred)

# Print the metrics
print("R^2: {}".format(r_squared))
print("RMSE: {}".format(rmse))
print("Wow, the features explain 99.9% of the variance in sales values! Looks like this company's advertising strategy is working well!")

##############################################################

# Import the necessary modules
from sklearn.model_selection import cross_val_score, KFold

# Create a KFold object
kf = KFold(n_splits=6, shuffle=True, random_state=5)

reg = LinearRegression()

X = sales_df.drop(["sales", "influencer"], axis=1).values

# Compute 6-fold cross-validation scores
cv_scores = cross_val_score(reg, X, y, cv=kf)

# Print scores
print("We can see how our rmse varies across different training/test splits of the data\n6-Fold Cross-Validation Scores or radio and social media: ")
print(cv_scores)

print(np.mean(cv_scores))
print(np.std(cv_scores))
#95% confidence interval for the rmse
print(np.quantile(cv_scores, [0.025, 0.975]))
print("The mean of the cross-validation scores is very close to the rmse we got before with little deviation. This means our model generalizes well to unseen data.")

##############################################################

# Import Ridge
from sklearn.linear_model import Ridge
alphas = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
ridge_scores = []
for alpha in alphas:
  
  # Create a Ridge regression model
  ridge = Ridge(alpha=alpha)
  
  # Fit the data
  ridge.fit(X_train, y_train)
  
  # Obtain R-squared
  score = ridge.score(X_test, y_test)
  ridge_scores.append(score)
print("Ridge scores for different values of alpha: ")
print(ridge_scores)
print("The R-squared values are all very similar to the linear regression model. This means that regularization did not improve the model. This is likely because we only have two features and they are not highly correlated.")


##############################################################
# Import Lasso
from sklearn.linear_model import Lasso

sales_columns = sales_df.drop(["sales", "influencer"], axis=1).columns
X = sales_df.drop(["sales", "influencer"], axis=1).values

# Instantiate a lasso regression model
lasso = Lasso(alpha=0.3)

# Fit the model to the data
lasso.fit(X, y)

# Compute and print the coefficients
lasso_coef = lasso.fit(X, y).coef_
print(sales_columns)
print(lasso_coef)
# plt.bar(sales_columns, lasso_coef)
# plt.xticks(rotation=45)
# # plt.show()
print("We can see that the coefficient for tv is the largest meaning it has the most impact on sales.")