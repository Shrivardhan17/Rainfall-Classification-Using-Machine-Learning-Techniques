from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

# Global variables
crop_model = None
crop_scaler = StandardScaler()


def train_crop_model():
    global crop_model, crop_scaler

    print("🌾 Loading crop dataset...")

    df = pd.read_csv("crop_dataset.csv")

    # Clean column names
    df.columns = df.columns.str.strip()

    # Features & Target
    X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
    y = df['label']

    # Handle missing values
    X = X.fillna(X.mean())

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scaling
    X_train = crop_scaler.fit_transform(X_train)
    X_test = crop_scaler.transform(X_test)

    # Model
    crop_model = RandomForestClassifier(n_estimators=100, random_state=42)
    crop_model.fit(X_train, y_train)

    print("✅ Crop model trained successfully!")


def predict_crop(data):
    global crop_model, crop_scaler

    if crop_model is None:
        return "Model not trained"

    try:
        values = [[
            float(data['N']),
            float(data['P']),
            float(data['K']),
            float(data['temperature']),
            float(data['humidity']),
            float(data['ph']),
            float(data['rainfall'])
        ]]

        values = crop_scaler.transform(values)

        prediction = crop_model.predict(values)[0]

        return prediction

    except Exception as e:
        return f"Error: {str(e)}"