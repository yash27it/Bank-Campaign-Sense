import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib

df = pd.read_csv("bank.csv")

le_dict = {}
for col in df.select_dtypes(include="object").columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

selected_cols = [
    "age", "balance", "duration", "campaign",
    "job", "marital", "education"
]

X = df[selected_cols]
y = df["deposit"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

joblib.dump(model, "model.pkl")
joblib.dump(le_dict, "encoders.pkl")
joblib.dump(X.columns.tolist(), "columns.pkl")

print("✅ Model saved successfully!")