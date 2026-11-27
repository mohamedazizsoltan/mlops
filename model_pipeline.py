import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report


def prepare_data():
    """
    Charger le dataset Iris et le diviser en données
    d'entraînement et de test.
    """
    iris = load_iris()

    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("Les données ont été préparées avec succès.")

    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
    """
    Entraîner le modèle Decision Tree.
    """
    model = DecisionTreeClassifier(random_state=42)

    model.fit(X_train, y_train)

    print("Le modèle a été entraîné avec succès.")

    return model


def save_model(model, filename="iris_model.pkl"):
    """
    Sauvegarder le modèle entraîné.
    """
    joblib.dump(model, filename)

    print(f"Modèle sauvegardé dans {filename}")


def load_model(filename="iris_model.pkl"):
    """
    Charger un modèle sauvegardé.
    """
    model = joblib.load(filename)

    print(f"Modèle chargé depuis {filename}")

    return model


def evaluate_model(model, X_test, y_test):
    """
    Évaluer les performances du modèle.
    """
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy : {accuracy}")

    print("\nClassification Report :")
    print(classification_report(y_test, y_pred))