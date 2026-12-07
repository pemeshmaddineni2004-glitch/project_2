import flask
from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

from sklearn.neighbors import KNeighborsClassifier

with open("PJT_2.pkl", "rb") as f:
    model = pickle.load(f)


@app.route("/")
def default_site():
    return render_template("index.html")


@app.route("/predict", methods=['GET', 'POST'])
def prediction():

    value = [
        float(request.form["fixed_acidity"]),
        float(request.form["volatile_acidity"]),
        float(request.form["citric_acid"]),
        float(request.form["residual_sugar"]),
        float(request.form["chlorides"]),
        float(request.form["free_sulfur_dioxide"]),
        float(request.form["total_sulfur_dioxide"]),
        float(request.form["density"]),
        float(request.form["pH"]),
        float(request.form["sulphates"]),
        float(request.form["alcohol"]),
        float(request.form["Id"])
    ]

    value = np.array([value])

    result = model.predict(value)[0]

    return render_template("index.html", prediction_text=result)


if __name__ == "__main__":
    app.run(debug=True)