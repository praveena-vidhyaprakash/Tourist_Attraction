from flask import Flask, render_template
import pandas as pd
import pickle
import folium

app = Flask(__name__)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

@app.route("/")
def index():
    
    df = pd.read_csv("dataset.csv")
    coords_scaled = scaler.transform(df[['latitude', 'longitude']])
    clusters = model.fit_predict(coords_scaled)
    df["cluster"] = clusters

    cluster_dict = {}
    for _, row in df.iterrows():
        cluster_dict.setdefault(row["cluster"], []).append(row["name"])

    m = folium.Map(location=[df["latitude"].mean(), df["longitude"].mean()], zoom_start=12)
    colors = ['red', 'blue', 'green', 'purple', 'orange', 'darkred', 'cadetblue']

    for _, row in df.iterrows():
        color = 'black' if row["cluster"] == -1 else colors[row["cluster"] % len(colors)]
        cluster_members = "<br>".join(cluster_dict[row["cluster"]])
        popup_content = f"""
        <b>{row['name']}</b><br>
        Latitude: {row['latitude']}<br>
        Longitude: {row['longitude']}<br>
        Cluster: {row['cluster']}<br><br>
        <b>Other places in this cluster:</b><br>
        {cluster_members}
        """
        folium.Marker(
            [row["latitude"], row["longitude"]],
            popup=popup_content,
            icon=folium.Icon(color=color)
        ).add_to(m)

    summary_html = "<h2>Cluster Summary</h2><table border='1' style='border-collapse:collapse;width:100%'><tr><th>Cluster</th><th>Members</th></tr>"
    for cluster_id, members in cluster_dict.items():
        summary_html += f"<tr><td>{cluster_id}</td><td>{', '.join(members)}</td></tr>"
    summary_html += "</table>"

    map_html = m._repr_html_()
    return render_template("index.html", map_html=map_html, summary_html=summary_html)

if __name__ == "__main__":
    app.run(debug=True)

