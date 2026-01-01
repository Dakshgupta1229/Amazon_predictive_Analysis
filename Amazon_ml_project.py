import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

df = pd.read_csv("Amazon.csv")

print(df.head())
print(df.info())

df["Profit"] = df["TotalAmount"] - (
    (df["UnitPrice"] * df["Quantity"]) + df["Tax"] + df["ShippingCost"] - df["Discount"]
)

df[["Quantity","UnitPrice","Discount","Tax","ShippingCost","TotalAmount","Profit"]].hist(figsize=(12,8))
plt.suptitle("Distribution of Numeric Features")
plt.show()

plt.figure(figsize=(10,6))
sns.heatmap(df.select_dtypes(include="number").corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

numeric_df = df.select_dtypes(include=["int64","float64"])
Q1 = numeric_df.quantile(0.25)
Q3 = numeric_df.quantile(0.75)
IQR = Q3 - Q1

mask = ((numeric_df < (Q1 - 1.5*IQR)) | (numeric_df > (Q3 + 1.5*IQR))).any(axis=1)
df_clean = df[~mask].copy()

print("Original:", df.shape)
print("After Cleaning:", df_clean.shape)

df_clean = df_clean.sort_values("Profit")
total = len(df_clean)

cut1 = int(total/3)
cut2 = int(2*total/3)

df_clean.loc[df_clean.index[:cut1], "Profit_Category"] = "Low"
df_clean.loc[df_clean.index[cut1:cut2], "Profit_Category"] = "Medium"
df_clean.loc[df_clean.index[cut2:], "Profit_Category"] = "High"

df_clean.drop(["OrderID","CustomerID","ProductID","SellerID","OrderDate"], axis=1, inplace=True)

le = LabelEncoder()
cat_cols = ["CustomerName","ProductName","Category","Brand",
            "PaymentMethod","OrderStatus","City","State","Country"]

for col in cat_cols:
    df_clean[col] = le.fit_transform(df_clean[col])

X = df_clean.drop("Profit_Category", axis=1)
y = df_clean["Profit_Category"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42
)

X_reg = df_clean[["TotalAmount"]]
y_reg = df_clean["Profit"]

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.3, random_state=42
)

lr = LinearRegression()
lr.fit(X_train_reg, y_train_reg)
pred_reg = lr.predict(X_test_reg)

print("\nRegression Performance")
print("MAE:", mean_absolute_error(y_test_reg, pred_reg))
print("RMSE:", np.sqrt(mean_squared_error(y_test_reg, pred_reg)))
print("R2:", r2_score(y_test_reg, pred_reg))

models = {
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(n_estimators=120, random_state=42)
}

accuracies = []

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    accuracies.append(acc)

    plt.figure()
    sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt="d")
    plt.title(name + " Confusion Matrix")
    plt.show()

    print(name, "Accuracy:", acc)

plt.bar(models.keys(), accuracies)
plt.ylabel("Accuracy")
plt.title("Model Comparison")
plt.show()

sample = df_clean.sample(2000)
sample_scaled = scaler.fit_transform(sample.drop("Profit_Category", axis=1))

kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(sample_scaled)

pca = PCA(n_components=2)
pc = pca.fit_transform(sample_scaled)

plt.scatter(pc[:,0], pc[:,1], c=clusters)
plt.title("KMeans Clustering with PCA")
plt.show()
