
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("data/diamonds.csv", low_memory=False)

# Convert numerical columns
numeric_cols = ["carat", "depth", "table", "price", "x", "y", "z"]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove invalid or missing rows
df = df.dropna()

# Separate features and target
X = df.drop(columns=["price"])
y = df["price"]

# Encode categorical features
X = pd.get_dummies(X, drop_first=True, dtype=int)

# Scale features
scaler = StandardScaler()
X = pd.DataFrame(
    scaler.fit_transform(X),
    columns=X.columns
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Save datasets
train = X_train.copy()
train["price"] = y_train.values

test = X_test.copy()
test["price"] = y_test.values

train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

print("Data preprocessing completed!")
print("Training dataset:", train.shape)
print("Testing dataset:", test.shape)
