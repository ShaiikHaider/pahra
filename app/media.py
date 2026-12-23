"""Image and voice input for the demo: the same readers as in our tests (scripts/eval_media.py).
  image  English: Windows OCR. Hindi / Telugu: Tesseract (tessdata_best).
  voice  English only: whisper.cpp small, on the CPU. Hindi / Telugu speech is read too poorly to show (caught 17.5% / 9%).
Uploads are converted by ffmpeg in a temporary folder on D: that is deleted right after reading."""
import base64, json, re, subprocess, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import os
ENG = Path(os.environ.get("PAHRA_TOOLS", ROOT / "tools"))
FFMPEG = ENG / r"ffmpeg\ffmpeg-9.1-full_build\bin\ffmpeg.exe"
WHISPER, WMODEL = ENG / r"whisper.cpp\bin\Release\whisper-cli.exe", ENG / r"whisper.cpp\models\ggml-small.bin"
TESS, TESSDATA = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"), ENG / "tessdata"
TMP = ROOT / "cache/tmp"
MAX_BYTES, MAX_SECONDS = 15_000_000, 60
FRAME = re.compile(r"\W*(Community notice board|Posted by a member|Reply . Share . Report)")   # frame of our own test pictures
NOWIN = 0x08000000   # CREATE_NO_WINDOW


def _run(cmd, timeout):
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          stdin=subprocess.DEVNULL, timeout=timeout, creationflags=NOWIN)


def read(kind, lang, b64):
    """-> text found in the picture / said in the recording. Raises ValueError with a message for the user."""
    if kind not in ("image", "voice") or lang not in ("en", "hi", "te"):
        raise ValueError("Choose image or voice, and English, Hindi or Telugu.")
    if kind == "voice" and lang != "en":
        raise ValueError("Voice works in English only. Use an image for Hindi and Telugu.")
    raw = base64.b64decode(b64, validate=True)
    if len(raw) > MAX_BYTES:
        raise ValueError("The file is larger than 15 MB. Use a smaller one.")
    TMP.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TMP, prefix="upload_") as d:
        d = Path(d); src = d / "upload.bin"; src.write_bytes(raw)
        out = d / ("x.png" if kind == "image" else "x.wav")
        # -protocol_whitelist file: an uploaded playlist-type file cannot make ffmpeg open network addresses
        opt = ["-frames:v", "1", "-vf", "scale='min(2600,iw)':-2"] if kind == "image" else ["-vn", "-t", MAX_SECONDS, "-ar", 16000, "-ac", 1]
        p = _run([FFMPEG, "-v", "error", "-protocol_whitelist", "file", "-i", src, *opt, out], 60)
        if p.returncode or not out.exists():
            raise ValueError("This file could not be opened. Use a PNG or JPG picture, or a WAV, MP3 or M4A recording.")
        if kind == "voice":
            return " ".join(_run([WHISPER, "-m", WMODEL, "-f", out, "-l", "en", "-nt", "-np", "-t", 4], 180).stdout.split())
        if lang == "en":
            _run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ROOT / "scripts/ocr_win.ps1", "-dir", d], 60)
            j = d / "ocr_win.json"
            t = json.loads(j.read_text(encoding="utf-8-sig")).get("x.png") or "" if j.exists() else ""
        else:
            t = _run([TESS, out, "stdout", "-l", {"hi": "hin+eng", "te": "tel+eng"}[lang], "--tessdata-dir", TESSDATA], 90).stdout
    return "\n".join(l.strip() for l in t.split("\n") if l.strip() and not FRAME.match(l.strip()))
