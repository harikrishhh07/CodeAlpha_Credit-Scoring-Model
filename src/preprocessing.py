import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def preprocess_data(df, target_column="default"):
    """
    Preprocess dataset:
    - If target column is missing, create synthetic one.
    - Handle missing values
    - Encode categorical variables
    - Split into train/test
    - Scale features
    """
    # If target column not present, create one
    if target_column not in df.columns:
        print(f"[INFO] Target column '{target_column}' not found. Creating synthetic target...")
        # Rule: High risk (1) if Credit amount > 4000, else Low risk (0)
        df["Risk"] = (df["Credit amount"] > 4000).astype(int)
        target_column = "Risk"

    # Drop index column if it exists
    if "Unnamed: 0" in df.columns:
        df = df.drop("Unnamed: 0", axis=1)

    # Drop rows with missing values
    df = df.dropna()

    # Encode categorical variables
    df = pd.get_dummies(df, drop_first=True)

    # Split features and target
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test
