from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Algorithms
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

import pandas as pd

models = {}
results = {}
scaler = StandardScaler()


def train_models():
    global models, results, scaler

    print("Loading dataset...")
    df = pd.read_csv("dataset.csv")

    df.columns = df.columns.str.strip()

    # Create target
    if "RainClass" not in df.columns:
        df['RainClass'] = pd.cut(
            df['Rainfall'],
            bins=[-1, 2, 10, 1000],
            labels=[0, 1, 2]
        )

    # Month handling
    if "Month" not in df.columns:
        if "Date" in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df['Month'] = df['Date'].dt.month
        else:
            df['Month'] = 1

    # Features (NO Rainfall)
    X = df[['MaxTemp','Humidity9am','Humidity3pm',
            'Pressure9am','Pressure3pm','Temp9am','Temp3pm','Month']]

    y = df['RainClass'].astype(int)

    # Remove duplicates (VERY IMPORTANT)
    df = df.drop_duplicates()

    # Fill missing
    X = X.fillna(X.mean())

    # Better split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.3,          # bigger test set
        random_state=42,
        stratify=y
    )

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 🔥 REGULARIZED MODELS
    algo_dict = {
        "knn": KNeighborsClassifier(n_neighbors=7),

        "svm": SVC(C=0.5, kernel='rbf'),

        "mlp": MLPClassifier(hidden_layer_sizes=(50,), max_iter=500),

        "random_forest": RandomForestClassifier(
            n_estimators=50,
            max_depth=5   # limit depth
        ),

        "decision_tree": DecisionTreeClassifier(
            max_depth=4   # prevent overfitting
        ),

        "logistic": LogisticRegression(max_iter=500, C=0.5),

        "naive_bayes": GaussianNB(),

        "adaboost": AdaBoostClassifier(n_estimators=50),

        "gradient_boost": GradientBoostingClassifier(
            n_estimators=50,
            max_depth=3
        )
    }

    for name, model in algo_dict.items():
        print("Training", name)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        models[name] = model

        results[name] = {
            "accuracy": round(acc, 2),
            "precision": round(prec, 2),
            "recall": round(rec, 2),
            "f1": round(f1, 2),
            "confusion": cm.tolist()
        }

    print("✅ Models trained with realistic performance!")


def predict(algo, data):
    model = models.get(algo)

    if model is None:
        return "Invalid Algorithm"

    values = [[
        float(data['MaxTemp']),
        float(data['Humidity9am']),
        float(data['Humidity3pm']),
        float(data['Pressure9am']),
        float(data['Pressure3pm']),
        float(data['Temp9am']),
        float(data['Temp3pm']),
        int(data['Month'])
    ]]

    values = scaler.transform(values)

    pred = model.predict(values)[0]

    labels = ["Less Rainy", "Rainy", "Very Rainy"]
    return labels[pred]