import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
import pickle

df = pd.read_csv("dataset.csv")
coords = df[['latitude', 'longitude']]

scaler = StandardScaler()
coords_scaled = scaler.fit_transform(coords)

dbscan = DBSCAN(eps=0.2, min_samples=2, n_jobs=1)
dbscan.fit(coords_scaled)

df['cluster'] = dbscan.labels_
df.to_csv("clustered_dataset.csv", index=False)
print("Clustered dataset saved!")

with open("model.pkl", "wb") as f:
    pickle.dump(dbscan, f)
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Model and scaler saved!")
