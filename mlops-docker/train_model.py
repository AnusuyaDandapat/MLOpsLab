import json

# Small demonstration dataset:
# Each sample contains 13 numerical features.
# Labels: 0, 1 and 2 represent three wine classes.

dataset = [
    ([13.2, 2.7, 2.5, 18.0, 100, 2.5, 2.8, 0.3, 1.8, 5.0, 1.0, 3.0, 1000], 0),
    ([13.5, 2.6, 2.4, 17.0, 105, 2.6, 2.9, 0.3, 1.7, 5.2, 1.1, 3.1, 1100], 0),
    ([13.0, 2.8, 2.6, 19.0, 98, 2.4, 2.7, 0.3, 1.9, 4.8, 1.0, 2.9, 950], 0),

    ([12.0, 1.8, 2.2, 20.0, 90, 1.8, 1.5, 0.4, 1.5, 2.5, 1.0, 2.0, 500], 1),
    ([12.2, 1.9, 2.3, 21.0, 92, 1.9, 1.6, 0.4, 1.6, 2.7, 1.1, 2.1, 550], 1),
    ([11.8, 1.7, 2.1, 19.0, 88, 1.7, 1.4, 0.4, 1.4, 2.3, 0.9, 1.9, 480], 1),

    ([13.8, 3.5, 2.8, 22.0, 110, 1.5, 1.0, 0.5, 1.2, 7.0, 0.7, 1.5, 700], 2),
    ([14.0, 3.6, 2.9, 23.0, 112, 1.6, 1.1, 0.5, 1.3, 7.2, 0.8, 1.6, 750], 2),
    ([13.6, 3.4, 2.7, 21.0, 108, 1.4, 0.9, 0.5, 1.1, 6.8, 0.7, 1.4, 680], 2)
]

# Group samples by class
class_samples = {0: [], 1: [], 2: []}

for features, label in dataset:
    class_samples[label].append(features)

# Calculate the centroid (mean) for each class
centroids = {}

for label, samples in class_samples.items():
    centroid = []

    for i in range(13):
        mean_value = sum(sample[i] for sample in samples) / len(samples)
        centroid.append(mean_value)

    centroids[str(label)] = centroid

# Save the trained model
model = {
    "centroids": centroids,
    "classes": ["class_0", "class_1", "class_2"]
}

with open("model.json", "w") as file:
    json.dump(model, file, indent=4)

print("Model training completed.")
print("Model saved as model.json")