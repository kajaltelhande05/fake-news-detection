from flask import Flask, render_template, request
import joblib

# Initialize Flask app
app = Flask(__name__)

# Load trained model and TF-IDF vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        news = request.form["news"]

        # Convert text into TF-IDF features
        news_vector = vectorizer.transform([news])

        # Predict
        prediction = model.predict(news_vector)

        if prediction[0] == 1:
            result = "🟢 Real News"
        else:
            result = "🔴 Fake News"

        return render_template(
            "index.html",
            prediction_text=result,
            news_text=news
        )


if __name__ == "__main__":
    app.run(debug=True)
