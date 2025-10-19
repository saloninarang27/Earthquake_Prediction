import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsRegressor

warnings.filterwarnings('ignore')

def run():
    # Get the absolute path to the script's directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Construct the absolute path to the CSV file
    csv_path = os.path.join(script_dir, 'Dataset', 'Earthquake_Data.csv')
    # Construct the absolute path to the plots directory
    plots_dir = os.path.join(script_dir, 'plots')

    # Read CSV file with space delimiter
    df = pd.read_csv(csv_path, delimiter=r'\s+')

    new_column_names = ["Date(YYYY/MM/DD)", "Time(UTC)", "Latitude(deg)", "Longitude(deg)", "Depth(km)",
                        "Magnitude(ergs)",
                        "Magnitude_type", "No_of_Stations", "Gap", "Close", "RMS", "SRC", "EventID"]

    df.columns = new_column_names
    ts = pd.to_datetime(df["Date(YYYY/MM/DD)"] + " " + df["Time(UTC)"])
    df = df.drop(["Date(YYYY/MM/DD)", "Time(UTC)"], axis=1)
    df.index = ts
    
    # Partition the data into Training and Testing data
    X = df[['Latitude(deg)', 'Longitude(deg)', 'Depth(km)', 'No_of_Stations']]
    y = df['Magnitude(ergs)']

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

    scores = {"Model name": ["Linear regression", "SVM", "Random Forest", "KNN"], "mse": [], "R^2": []}

    # Linear regression
    regressor = LinearRegression()
    regressor.fit(X_train, y_train)
    y_pred = regressor.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    scores['mse'].append(mse)
    scores['R^2'].append(r2)
    print("Linear Regression R^2: {:.2f}, MSE: {:.2f}".format(r2, mse))

    # SVM
    subset_size = 500
    X_train_subset = X_train[:subset_size]
    y_train_subset = y_train[:subset_size]
    svm = SVR(kernel='rbf', C=1e3, gamma=0.1)
    svm.fit(X_train_subset, y_train_subset)
    y_pred_svm = svm.predict(X_test)
    r2_svm = r2_score(y_test, y_pred_svm)
    mse_svm = mean_squared_error(y_test, y_pred_svm)
    scores['mse'].append(mse_svm)
    scores['R^2'].append(r2_svm)
    print("SVM R^2: {:.2f}, MSE: {:.2f}".format(r2_svm, mse_svm))

    # Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    mse_rf = mean_squared_error(y_test, y_pred_rf)
    r2_rf = r2_score(y_test, y_pred_rf)
    scores['mse'].append(mse_rf)
    scores['R^2'].append(r2_rf)
    print('Random Forest Mean Squared Error: ', mse_rf)
    print('Random Forest R^2 Score: ', r2_rf)

    # K-Nearest Neighbors (KNN)
    knn = KNeighborsRegressor(n_neighbors=5)  # You can tune the number of neighbors
    knn.fit(X_train, y_train)
    y_pred_knn = knn.predict(X_test)
    mse_knn = mean_squared_error(y_test, y_pred_knn)
    r2_knn = r2_score(y_test, y_pred_knn)
    scores['mse'].append(mse_knn)
    scores['R^2'].append(r2_knn)
    print(f'KNN Mean Squared Error: {mse_knn}')
    print(f'KNN R^2 Score: {r2_knn}')

    # Naive Bayes for classification
    df['Magnitude_Category'] = pd.cut(df['Magnitude(ergs)'], bins=[0, 5, 6, 7, np.inf],
                                      labels=['Minor', 'Moderate', 'Strong', 'Major'])
    le = LabelEncoder()
    df['Magnitude_Category_Encoded'] = le.fit_transform(df['Magnitude_Category'])
    scaler = MinMaxScaler()
    df[['Latitude(deg)', 'Longitude(deg)']] = scaler.fit_transform(df[['Latitude(deg)', 'Longitude(deg)']])
    X_nb = df[['Latitude(deg)', 'Longitude(deg)', 'No_of_Stations']]
    y_nb = df['Magnitude_Category_Encoded']
    X_train_nb, X_test_nb, y_train_nb, y_test_nb = train_test_split(X_nb, y_nb, test_size=0.3, random_state=42)
    gnb = GaussianNB()
    gnb.fit(X_train_nb, y_train_nb)
    y_pred_nb = gnb.predict(X_test_nb)
    accuracy = accuracy_score(y_test_nb, y_pred_nb)
    print('Naive Bayes Accuracy:', accuracy)
    
    scores_df = pd.DataFrame(scores)
    print("\nModel Comparison:")
    print(scores_df)
    
    print("\nBest model for regression:")
    print(scores_df[scores_df["mse"] == scores_df["mse"].min()])

    # Plotting
    # Linear Regression Plot
    plt.figure(figsize=(10, 6))
    sns.regplot(x=X_test['Latitude(deg)'], y=y_test, color='blue', scatter_kws={'s': 10}, label='Latitude')
    sns.regplot(x=X_test['Longitude(deg)'], y=y_test, color='red', scatter_kws={'s': 10}, label='Longitude')
    sns.regplot(x=X_test['Depth(km)'], y=y_test, color='yellow', scatter_kws={'s': 10}, label='Depth')
    sns.regplot(x=X_test['No_of_Stations'], y=y_test, color='violet', scatter_kws={'s': 10}, label='No. of Stations')
    plt.legend()
    plt.xlabel('Predictor Variables')
    plt.ylabel('Magnitude')
    plt.title('Multiple Linear Regression Model')
    plt.savefig(os.path.join(plots_dir, 'linear_regression.png'))
    plt.close()

    # SVM Plot
    plt.figure(figsize=(10, 6))
    features = df[['Magnitude(ergs)','Latitude(deg)']][:500].values
    classes = df['Magnitude_type'][:500].values
    color = ['y', 'b', 'g', 'k', 'm']
    for i in range(500):
        if classes[i] == 'ML':
            plt.scatter(features[i][0], features[i][1], s = 20, c = color[0])
        elif classes[i] == 'Mx':
            plt.scatter(features[i][0], features[i][1], s = 20, c = color[1])
        elif classes[i] == 'Md':
            plt.scatter(features[i][0], features[i][1], s = 20, c = color[2])
        else:
            plt.scatter(features[i][0], features[i][1], s = 20, c = color[4])
    plt.title('SVM Plot')
    plt.xlabel('Magnitude (ergs)')
    plt.ylabel('Latitude (deg)')
    plt.savefig(os.path.join(plots_dir, 'svm_plot.png'))
    plt.close()

    # Random Forest Feature Importance Plot
    plt.figure(figsize=(10, 6))
    importances = rf.feature_importances_
    features = ['Latitude', 'Longitude', 'Depth', 'No. of Stations']
    plt.bar(features, importances)
    plt.xlabel('Feature')
    plt.ylabel('Importance')
    plt.title('Feature Importance Plot')
    plt.savefig(os.path.join(plots_dir, 'random_forest_feature_importance.png'))
    plt.close()

    # Residual Plot
    plt.figure(figsize=(10, 6))
    sns.residplot(x=y_pred, y=y_test, color='orange')
    plt.xlabel('Predicted Magnitude')
    plt.ylabel('Residual')
    plt.title('Residual Plot')
    plt.savefig(os.path.join(plots_dir, 'residual_plot.png'))
    plt.close()

    # KNN Plot
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred_knn, alpha=0.5)
    plt.xlabel('Actual Magnitude')
    plt.ylabel('Predicted Magnitude')
    plt.title('KNN: Actual vs. Predicted Magnitude')
    plt.savefig(os.path.join(plots_dir, 'knn_plot.png'))
    plt.close()

    print("\nPlots saved in the 'plots' directory.")

if __name__ == '__main__':
    run()