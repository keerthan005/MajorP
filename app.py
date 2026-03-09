from flask import Flask, render_template, request
import whisper
import os

app = Flask(__name__)

print("Loading Whisper model (this may take some time)...")
model = whisper.load_model("medium")
print("Model loaded successfully")

UPLOAD_FOLDER = "data/sample_audio"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    translation = ""

    if request.method == "POST":
        audio_file = request.files["audio"]
        selected_language = request.form["language"]  # ta, te, kn, ml

        if audio_file.filename == "":
            return render_template("index.html", translation="No file selected")

        audio_path = os.path.join(UPLOAD_FOLDER, audio_file.filename)
        audio_file.save(audio_path)

        print("Audio received:", audio_file.filename)
        print("Selected language:", selected_language)

        # 🔥 ML inference with language guidance
        result = model.transcribe(
            audio_path,
            task="translate",
            language=selected_language
        )

        translation = result["text"]

    return render_template("index.html", translation=translation)

if __name__ == "__main__":
    print("Starting Flask server...")
    app.run(host="127.0.0.1", port=5001, debug=True)
