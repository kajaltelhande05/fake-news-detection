from flask import Flask, render_template, request
import joblib
import os

app = Flask(__name__)

# Load trained model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        news = request.form.get("news")

        if not news.strip():
            return render_template(
                "index.html",
                prediction="Please enter some news text."
            )

        # Transform input text
        news_vector = vectorizer.transform([news])

        # Predict
        prediction = model.predict(news_vector)[0]

        if prediction == 0:
            result = "Fake News"
        else:
            result = "Real News"

        return render_template(
            "index.html",
            prediction=result,
            news=news
        )


if __name__ == "__main__":
    app.run(debug=True)
