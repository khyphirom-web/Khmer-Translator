import os
import subprocess
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, HTMLResponse
from faster_whisper import WhisperModel
from deep_translator import GoogleTranslator
import edge_tts

app = FastAPI()
os.makedirs("temp", exist_ok=True)
whisper_model = WhisperModel("base", device="cpu", compute_type="int8")

@app.get("/", response_class=HTMLResponse)
async def home():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/process-video/")
async def process_video(
    file: UploadFile = File(...),
    source_lang: str = Form("zh"),
    voice: str = Form("km-KH-PisethNeural")
):
    video_path = f"temp/{file.filename}"
    audio_path = "temp/extracted_audio.wav"
    khmer_audio_path = "temp/khmer_voice.mp3"
    output_video_path = f"temp/khmer_{file.filename}"

    with open(video_path, "wb") as f:
        f.write(await file.read())

    subprocess.run([
        "ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", audio_path
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    segments, _ = whisper_model.transcribe(audio_path, language=source_lang)
    full_original_text = " ".join([segment.text for segment in segments])

    translator = GoogleTranslator(source=source_lang, target="km")
    khmer_text = translator.translate(full_original_text)

    communicate = edge_tts.Communicate(khmer_text, voice)
    await communicate.save(khmer_audio_path)

    subprocess.run([
        "ffmpeg", "-y", "-i", video_path, "-i", khmer_audio_path,
        "-c:v", "copy", "-map", "0:v:0", "-map", "1:a:0", "-shortest", output_video_path
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return FileResponse(output_video_path, media_type="video/mp4", filename=f"Khmer_{file.filename}")
