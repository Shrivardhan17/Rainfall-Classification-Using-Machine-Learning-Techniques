window.onload = function() {
    fetch(`/metrics/${algo}`)
    .then(res => res.json())
    .then(data => {

        let m = data.metrics;

        document.getElementById("metrics").innerHTML = `
            Accuracy: ${m.accuracy} <br>
            Precision: ${m.precision} <br>
            Recall: ${m.recall} <br>
            F1: ${m.f1}
        `;

        drawMetrics(m);
        drawConfusion(data.confusion_matrix);
    });
};

function drawMetrics(m){
    new Chart(document.getElementById("metricChart"), {
        type: 'bar',
        data: {
            labels: ["Accuracy","Precision","Recall","F1"],
            datasets: [{ data: [m.accuracy,m.precision,m.recall,m.f1] }]
        }
    });
}

function drawConfusion(matrix){

    const labels = ["Less Rainy", "Rainy", "Very Rainy"];
    const data = [];

    for (let i = 0; i < matrix.length; i++) {
        for (let j = 0; j < matrix[i].length; j++) {
            data.push({
                x: labels[j],
                y: labels[i],
                v: matrix[i][j]
            });
        }
    }

    new Chart(document.getElementById("confChart"), {
        type: 'matrix',
        data: {
            datasets: [{
                data: data,
                backgroundColor(ctx) {
                    const value = ctx.dataset.data[ctx.dataIndex].v;
                    const alpha = value / 50;
                    return `rgba(0, 123, 255, ${alpha})`;
                },
                width: ({chart}) => (chart.chartArea.width / 3) - 5,
                height: ({chart}) => (chart.chartArea.height / 3) - 5
            }]
        },
        options: {
            plugins: { legend: { display: false } },
            scales: {
                x: { type: 'category', labels: labels },
                y: { type: 'category', labels: labels }
            }
        }
    });
}

function predict(){
    let data = {
        MaxTemp: MaxTemp.value,
        Rainfall: Rainfall.value,   // ✅ FIXED
        Humidity9am: Humidity9am.value,
        Humidity3pm: Humidity3pm.value,
        Pressure9am: Pressure9am.value,
        Pressure3pm: Pressure3pm.value,
        Temp9am: Temp9am.value,
        Temp3pm: Temp3pm.value,
        Month: Month.value,
        algorithm: algo
    };

    fetch('/predict',{
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify(data)
    })
    .then(res=>res.json())
    .then(res=>{
        document.getElementById("result").innerText =
            "Prediction: " + res.prediction;
    });
}
function showAlgorithmInfo(algo) {

    const info = {
        knn: {
            title: "K-Nearest Neighbors (KNN)",
            desc: "KNN works by finding the 'K' closest data points to the input and assigns the majority class among them. It is simple and based on distance calculation."
        },
        svm: {
            title: "Support Vector Machine (SVM)",
            desc: "SVM finds the best boundary (hyperplane) that separates classes with maximum margin. It is powerful for high-dimensional data."
        },
        mlp: {
            title: "Multi-Layer Perceptron (MLP)",
            desc: "MLP is a neural network that learns complex patterns using multiple layers of neurons and backpropagation."
        },
        random_forest: {
            title: "Random Forest",
            desc: "Random Forest builds multiple decision trees and combines their outputs to improve accuracy and reduce overfitting."
        },
        decision_tree: {
            title: "Decision Tree",
            desc: "Decision Tree splits data based on feature conditions and forms a tree-like structure to make predictions."
        },
        logistic: {
            title: "Logistic Regression",
            desc: "Logistic Regression predicts probabilities and classifies data using a sigmoid function."
        },
        naive_bayes: {
            title: "Naive Bayes",
            desc: "Naive Bayes uses probability and assumes features are independent to classify data efficiently."
        },
        adaboost: {
            title: "AdaBoost",
            desc: "AdaBoost combines weak models and focuses more on misclassified data to improve performance."
        },
        gradient_boost: {
            title: "Gradient Boosting",
            desc: "Gradient Boosting builds models sequentially where each new model corrects previous errors."
        }
    };

    let data = info[algo];

    document.getElementById("algoInfo").innerHTML = `
        <h3>🧠 ${data.title}</h3>
        <p>${data.desc}</p>
    `;
}