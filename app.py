from flask import Flask, render_template, request, jsonify
from model import results, train_models, predict
from model1 import train_crop_model, predict_crop
app = Flask(__name__)

# Train once
train_models()
train_crop_model()
@app.route('/crop')
def crop_page():
    return render_template('crop.html')
@app.route('/predict_crop', methods=['POST'])
def crop_prediction():
    data = request.json

    result = predict_crop(data)

    return jsonify({"crop": result})
@app.route('/')
def home():
    return render_template('home.html')


@app.route('/dashboard/<algo>')
def dashboard(algo):
    return render_template('dashboard.html', algo=algo)


@app.route('/metrics/<algo>')
def metrics(algo):
    if algo not in results:
        return jsonify({"error": "Invalid algorithm"}), 400

    return jsonify({
        "metrics": results[algo],
        "confusion_matrix": results[algo]["confusion"]
    })


@app.route('/predict', methods=['POST'])
def predict_route():
    data = request.json
    algo = data.get("algorithm")

    if not algo:
        return jsonify({"error": "Algorithm not selected"}), 400

    result = predict(algo, data)

    return jsonify({"prediction": result})


if __name__ == '__main__':
    app.run(debug=True)