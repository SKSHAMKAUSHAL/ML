"""
WEEK 1: Machine Learning & AI - Titanic Survival Prediction (Data Cleaning Project)
Dataset: titanic.csv / train.csv
Output: cleaned_dataset.csv, age_distribution.png, titanic_model.joblib
"""

import os
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


def run_pipeline():
    print("=" * 60)
    print("STEP 1: Loading & Inspecting Dataset")
    print("=" * 60)
    csv_filename = "titanic.csv" if os.path.exists("titanic.csv") else "train.csv"
    df = pd.read_csv(csv_filename)
    print(f"Loaded: {csv_filename} with shape {df.shape}")
    print("\n--- Dataset Info ---")
    df.info()
    print("\n--- Missing Values Count Per Column ---")
    missing_counts = df.isnull().sum()
    print(missing_counts[missing_counts > 0])
    print("\n--- Descriptive Statistics ---")
    print(df.describe())

    print("\n" + "=" * 60)
    print("STEP 2: Handling Missing Data")
    print("=" * 60)
    age_median = float(df["Age"].median())
    df["Age"] = df["Age"].fillna(age_median)
    print(f"Imputed missing 'Age' with median: {age_median:.2f}")

    embarked_mode = str(df["Embarked"].mode()[0])
    df["Embarked"] = df["Embarked"].fillna(embarked_mode)
    print(f"Imputed missing 'Embarked' with mode: '{embarked_mode}'")

    drop_cols = ["Cabin", "PassengerId", "Name", "Ticket"]
    df = df.drop(columns=drop_cols)
    print(f"Dropped redundant/high-null columns: {drop_cols}")
    print("\nMissing values after cleaning:")
    print(df.isnull().sum())

    print("\n" + "=" * 60)
    print("STEP 3: Visualizing Age Distribution")
    print("=" * 60)
    plt.figure(figsize=(9, 5))
    sns.histplot(
        df["Age"],
        kde=True,
        bins=30,
        color="darkcyan",
        edgecolor="black",
        line_kws={"linewidth": 2},
    )
    plt.axvline(
        age_median,
        color="crimson",
        linestyle="--",
        linewidth=2,
        label=f"Median Age ({age_median:.1f})",
    )
    plt.title("Titanic: Age Distribution After Median Imputation", fontsize=14, fontweight="bold")
    plt.xlabel("Age (years)", fontsize=12)
    plt.ylabel("Passenger Count", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("age_distribution.png", dpi=300)
    plt.close()
    print("Saved plot to: 'age_distribution.png'")

    print("\n" + "=" * 60)
    print("STEP 4: Categorical Encoding")
    print("=" * 60)
    le = LabelEncoder()
    df["Sex"] = le.fit_transform(df["Sex"])
    print("Encoded 'Sex' using LabelEncoder -> female: 0, male: 1")

    ohe = OneHotEncoder(drop="first", sparse_output=False, dtype=int)
    embarked_encoded = ohe.fit_transform(df[["Embarked"]])
    embarked_cols = list(ohe.get_feature_names_out(["Embarked"]))
    embarked_df = pd.DataFrame(embarked_encoded, columns=embarked_cols, index=df.index)
    df = pd.concat([df.drop(columns=["Embarked"]), embarked_df], axis=1)
    print(f"One-Hot Encoded 'Embarked' -> Added columns: {embarked_cols}")

    print("\n" + "=" * 60)
    print("STEP 5: Exporting Cleaned CSV")
    print("=" * 60)
    df.to_csv("cleaned_dataset.csv", index=False)
    df.to_csv("titanic_cleaned.csv", index=False)
    print("Cleaned CSV generated successfully: 'cleaned_dataset.csv' (and 'titanic_cleaned.csv')")
    print(f"Cleaned dataset shape: {df.shape}")
    print(f"Missing values in cleaned dataset: {df.isnull().sum().sum()}")

    print("\n" + "=" * 60)
    print("STEP 6: Train / Test Split & Decision Tree Classifier")
    print("=" * 60)
    X = df.drop(columns=["Survived"])
    y = df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Training features shape: {X_train.shape}, Labels: {y_train.shape}")
    print(f"Testing features shape:  {X_test.shape}, Labels: {y_test.shape}")

    model = DecisionTreeClassifier(max_depth=4, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Model Test Accuracy: {acc * 100:.2f}%")

    joblib.dump(model, "titanic_model.joblib")
    print("Model saved to: 'titanic_model.joblib'")
    print("\nZero errors. All tasks completed successfully!")
    return df, acc

if __name__ == "__main__":
    run_pipeline()
