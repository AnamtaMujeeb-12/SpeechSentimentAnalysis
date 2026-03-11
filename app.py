from flask import Flask, render_template, request
import whisper
from transformers import pipeline
import os

app = Flask(__name__)

# load models once
model = whisper.load_model("base")
sentiment_model = pipeline("sentiment-analysis")

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():

    audio_file = request.files["audio"]

    filepath = os.path.join(UPLOAD_FOLDER, audio_file.filename)
    audio_file.save(filepath)

    # speech to text
    result = model.transcribe(filepath)
    transcribe = result["text"]

    # sentiment analysis
    sentiment = sentiment_model(transcribe)

    return render_template(
        "index.html",
        transcription=transcribe,
        sentiment=sentiment
    )


if __name__ == "__main__":
    app.run(debug=True)