import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(file_path):
    """
    Charger le dataset.
    """

    df = pd.read_csv(file_path)

    print("=" * 50)
    print("Dataset chargé avec succès")
    print("Shape :", df.shape)
    print("=" * 50)

    return df


def check_missing_values(df):
    """
    Vérification des valeurs manquantes.
    """

    missing = df.isnull().sum()

    print("\nValeurs manquantes :")
    print(missing[missing > 0])

    return missing


def check_duplicates(df):
    """
    Vérification des doublons.
    """

    duplicates = df.duplicated().sum()

    print(f"\nNombre de doublons : {duplicates}")

    return duplicates


def remove_duplicates(df):

    before = df.shape[0]

    df = df.drop_duplicates()

    after = df.shape[0]

    print(f"\nDoublons supprimés : {before - after}")

    return df


def split_features_target(df):

    X = df.drop("Class", axis=1)

    y = df["Class"]

    return X, y


def train_test_split_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTrain shape :", X_train.shape)
    print("Test shape :", X_test.shape)

    return X_train, X_test, y_train, y_test


def scale_data(X_train, X_test):

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test)

    return (
        X_train_scaled,
        X_test_scaled,
        scaler
    )


def save_processed_data(
        X_train,
        X_test,
        y_train,
        y_test,
        output_dir="data/processed"
):

    os.makedirs(output_dir, exist_ok=True)

    pd.DataFrame(X_train).to_csv(
        f"{output_dir}/X_train.csv",
        index=False
    )

    pd.DataFrame(X_test).to_csv(
        f"{output_dir}/X_test.csv",
        index=False
    )

    pd.DataFrame(y_train).to_csv(
        f"{output_dir}/y_train.csv",
        index=False
    )

    pd.DataFrame(y_test).to_csv(
        f"{output_dir}/y_test.csv",
        index=False
    )

    print("\nDonnées sauvegardées")


def preprocess_pipeline(file_path):

    df = load_data(file_path)

    check_missing_values(df)

    check_duplicates(df)

    df = remove_duplicates(df)

    X, y = split_features_target(df)

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = train_test_split_data(X, y)

    (
        X_train_scaled,
        X_test_scaled,
        scaler
    ) = scale_data(X_train, X_test)

    save_processed_data(
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test
    )

    return (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        scaler
    )