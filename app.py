import joblib
from fastapi import FastAPI
from pydantic import BaseModel

# Load bundled model
bundle = joblib.load("sorted_clustering_bundle.pkl")

app = FastAPI(
    title="SortED Clustering API with Meaning Labels",
    version="3.0"
)

# Input schema
class ClusterInput(BaseModel):
    attendance_score: float
    assignment_score: float
    event_score: float
    academic_score: float
    spi: float

# -----------------------------------------------------
# Final Label Mapping (based on your cluster centers)
# -----------------------------------------------------

ATTENDANCE_LABELS = {
    0: "High Attendance",
    2: "Medium Attendance",
    1: "Low Attendance"
}

ASSIGNMENT_LABELS = {
    2: "High Assignment Completion",
    1: "Medium Assignment Completion",
    0: "Low Assignment Completion"
}

EVENT_LABELS = {
    0: "High Participation",
    1: "Medium Participation",
    2: "Low Participation"
}

ACADEMIC_LABELS = {
    0: "High Academics",
    1: "Medium Academics",
    2: "Low Academics"
}

SPI_LABELS = {
    0: "High Overall Performance",
    2: "Medium Overall Performance",
    1: "Low Overall Performance"
}

# -----------------------------------------------------
# Prediction Endpoint
# -----------------------------------------------------
@app.post("/cluster/predict")
def predict_clusters(data: ClusterInput):

    features = data.model_dump()
    output = {}

    for feature in ["attendance_score", "assignment_score", "event_score", "academic_score", "spi"]:

        scaler = bundle[feature]["scaler"]
        model = bundle[feature]["model"]

        value = [[features[feature]]]
        scaled_value = scaler.transform(value)
        cluster_id = int(model.predict(scaled_value)[0])

        # Basic cluster ID output
        output[f"{feature}_cluster"] = cluster_id

        # Add human-readable label
        if feature == "attendance_score":
            output["attendance_label"] = ATTENDANCE_LABELS[cluster_id]
        elif feature == "assignment_score":
            output["assignment_label"] = ASSIGNMENT_LABELS[cluster_id]
        elif feature == "event_score":
            output["event_label"] = EVENT_LABELS[cluster_id]
        elif feature == "academic_score":
            output["academic_label"] = ACADEMIC_LABELS[cluster_id]
        elif feature == "spi":
            output["spi_label"] = SPI_LABELS[cluster_id]

    return output

