import pandas as pd
from scipy.stats import ttest_ind
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sales = pd.read_csv("data/sales_clean.csv")
inv = pd.read_csv("data/inventory.csv")

weekend = sales[sales["is_weekend"] == 1]["units_sold"]
weekday = sales[sales["is_weekend"] == 0]["units_sold"]
t, p = ttest_ind(weekend, weekday, equal_var=False)
print("Weekend avg:", round(weekend.mean(), 1))
print("Weekday avg:", round(weekday.mean(), 1))
print("p-value:", p)

stats = sales.groupby("product")["units_sold"].agg(["mean", "std"]).reset_index()
data = stats.merge(inv[["product", "price"]], on="product")
X = StandardScaler().fit_transform(data[["mean", "std", "price"]])
data["cluster"] = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(X)
data.to_csv("reports/clusters.csv", index=False)
print(data[["product", "cluster"]])