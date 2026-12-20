
import os
import json
import pickle
import random
from collections import Counter

random.seed(42)

# 1. Create project directories
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# 2. Generate a simple Iris-style dataset
data = []

for _ in range(150):
    label = random.randint(0, 2)

    if label == 0:
        features = [
            random.uniform(4.3, 5.8),
            random.uniform(2.3, 4.4)
        ]
    elif label == 1:
        features = [
            random.uniform(4.9, 7.0),
            random.uniform(2.0, 3.5)
        ]
    else:
        features = [
            random.uniform(6.0, 7.9),
            random.uniform(2.2, 3.8)
        ]

    data.append((features, label))

# 3. Split dataset into training and testing
random.shuffle(data)

split = int(0.8 * len(data))
train_data = data[:split]
test_data = data[split:]

# 4. Decision Tree implementation
def gini(groups):
    total = sum(len(group) for group in groups)
    score = 0

    for group in groups:
        if not group:
            continue

        counts = Counter(label for _, label in group)
        impurity = 1 - sum(
            (count / len(group)) ** 2
            for count in counts.values()
        )

        score += (len(group) / total) * impurity

    return score


def best_split(dataset):
    best_index = None
    best_value = None
    best_score = float("inf")
    best_groups = None

    for index in range(len(dataset[0][0])):
        values = sorted(set(row[0][index] for row in dataset))

        for value in values[:-1]:
            left = [row for row in dataset if row[0][index] <= value]
            right = [row for row in dataset if row[0][index] > value]

            score = gini([left, right])

            if score < best_score:
                best_index = index
                best_value = value
                best_score = score
                best_groups = (left, right)

    return best_index, best_value, best_groups


def build_tree(dataset, depth=0, max_depth=5):
    labels = [label for _, label in dataset]

    if len(set(labels)) == 1 or depth >= max_depth or len(dataset) < 4:
        return Counter(labels).most_common(1)[0][0]

    index, value, groups = best_split(dataset)

    if groups is None or not groups[0] or not groups[1]:
        return Counter(labels).most_common(1)[0][0]

    return {
        "index": index,
        "value": value,
        "left": build_tree(groups[0], depth + 1, max_depth),
        "right": build_tree(groups[1], depth + 1, max_depth)
    }


def predict(tree, features):
    if not isinstance(tree, dict):
        return tree

    if features[tree["index"]] <= tree["value"]:
        return predict(tree["left"], features)

    return predict(tree["right"], features)


# 5. Train model
print("Training Decision Tree model...")
model = build_tree(train_data)

# 6. Evaluate model
actual = [label for _, label in test_data]
predicted = [predict(model, features) for features, _ in test_data]

accuracy = sum(
    a == p for a, p in zip(actual, predicted)
) / len(actual)

classes = sorted(set(actual) | set(predicted))
metrics = {}

for cls in classes:
    tp = sum(a == cls and p == cls for a, p in zip(actual, predicted))
    fp = sum(a != cls and p == cls for a, p in zip(actual, predicted))
    fn = sum(a == cls and p != cls for a, p in zip(actual, predicted))

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    metrics[str(cls)] = {
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }

# 7. Save model
with open("models/decision_tree.pkl", "wb") as file:
    pickle.dump(model, file)

# 8. Save evaluation report
report = {
    "accuracy": accuracy,
    "class_metrics": metrics
}

with open("reports/metrics.json", "w") as file:
    json.dump(report, file, indent=4)

print("\nModel Training Completed!")
print(f"Accuracy: {accuracy:.2%}")
print("Evaluation report saved.")
print("Model saved successfully.")
