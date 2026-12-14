"""Sign translator backend: run with  uvicorn app:app --reload"""
import json, math, sqlite3, urllib.request
from contextlib import closing
from pathlib import Path

import mediapipe as mp
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageOps
from pydantic import BaseModel

ROOT = Path(__file__).parent
DB = ROOT / "signs.db"
N, MAX_PER_WORD = 132, 80
BASE = "https://storage.googleapis.com/mediapipe-models/"
MODELS = {
    "hand_landmarker.task": "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "face_landmarker.task": "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}
app = FastAPI()
models = None


def db():
    con = sqlite3.connect(DB)
    con.execute("CREATE TABLE IF NOT EXISTS samples (id INTEGER PRIMARY KEY, word TEXT, data TEXT)")
    return con


def load_models():
    global models
    if models is None:
        folder = ROOT / "models"
        folder.mkdir(exist_ok=True)
        for name, url in MODELS.items():
            if not (folder / name).exists():
                tmp = folder / (name + ".part")
                urllib.request.urlretrieve(BASE + url, tmp)
                tmp.rename(folder / name)
        opts = lambda n: BaseOptions(model_asset_path=str(folder / n))
        models = (
            vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=opts("hand_landmarker.task"), num_hands=2)),
            vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=opts("face_landmarker.task"), num_faces=1)),
        )
    return models


def features(img):
    """Same 132 numbers as build() in the web page. Returns None if no hand is found."""
    W, H = img.size
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(img))
    hand, face = load_models()
    hr = hand.detect(mp_img)
    if not hr.hand_landmarks:
        return None
    faces = face.detect(mp_img).face_landmarks
    px = lambda p: (p.x * W, p.y * H, p.z * W)
    eye, mouth = 1, None
    if faces:
        a, b, u, v = (px(faces[0][i]) for i in (33, 263, 13, 14))
        eye = math.hypot(a[0] - b[0], a[1] - b[1]) or 1
        mouth = ((u[0] + v[0]) / 2, (u[1] + v[1]) / 2)
    out, used = [0.0] * N, [False, False]
    for i, lm in enumerate(hr.hand_landmarks[:2]):
        k = 0 if hr.handedness[i][0].category_name == "Left" else 1
        if used[k]:
            k = 1 - k
        used[k] = True
        p = [px(q) for q in lm]
        w = p[0]
        r = [[q[d] - w[d] for d in range(3)] for q in p]
        size = max(math.hypot(*q) for q in r) or 1
        o = k * 66
        out[o:o + 63] = [c / size for q in r for c in q]
        if mouth:
            out[o + 63:o + 66] = [(w[0] - mouth[0]) / eye, (w[1] - mouth[1]) / eye, size / eye]
        else:
            out[o + 65] = -1     # no face in the picture: position unknown
    return [round(x, 4) for x in out]


def clean(word):
    word = word.strip().lower()
    if not word or len(word) > 40 or word == "__proto__":
        raise HTTPException(400, "Invalid word")
    return word


@app.get("/api/signs")
def get_signs():
    out = {}
    with closing(db()) as con:
        for word, data in con.execute("SELECT word, data FROM samples"):
            out.setdefault(word, []).append(json.loads(data))
    return out


@app.get("/api/isl-sequences")
def get_isl_sequences():
    path = ROOT / "models" / "isl_sequences.json"
    if not path.exists():
        return {"templates": []}
    return {"templates": json.loads(path.read_text(encoding="utf-8"))}


class Samples(BaseModel):
    word: str
    samples: list[list[float]]


@app.post("/api/samples")
def add_samples(body: Samples):
    word = clean(body.word)
    if len(body.samples) > 100 or any(len(s) != N or not all(map(math.isfinite, s)) for s in body.samples):
        raise HTTPException(400, "Invalid samples")
    with closing(db()) as con, con:
        con.executemany("INSERT INTO samples (word, data) VALUES (?, ?)",
                        [(word, json.dumps(s)) for s in body.samples])
    return {"saved": len(body.samples)}


@app.delete("/api/signs")
def delete_sign(word: str):
    with closing(db()) as con, con:
        con.execute("DELETE FROM samples WHERE word = ?", (word,))
    return {"ok": True}


def learn_dataset():
    """Learns every new picture in dataset/<word>/. Runs each time the server starts."""
    data = ROOT / "dataset"
    data.mkdir(exist_ok=True)
    pictures = [p for p in sorted(data.glob("*/*")) if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")]
    with closing(db()) as con:
        con.execute("CREATE TABLE IF NOT EXISTS seen (path TEXT PRIMARY KEY)")
        seen = {row[0] for row in con.execute("SELECT path FROM seen")}
        new = [p for p in pictures if p.relative_to(data).as_posix() not in seen]
        if not new:
            return
        load_models()
        learned = 0
        for i, path in enumerate(new, 1):
            word = path.parent.name.strip().lower()
            count = con.execute("SELECT COUNT(*) FROM samples WHERE word = ?", (word,)).fetchone()[0]
            if count >= MAX_PER_WORD:
                continue
            sample = None
            try:
                img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
                img.thumbnail((1280, 1280))
                sample = features(img)
            except Exception as e:
                print("Skipped", path, e)
            with con:
                con.execute("INSERT INTO seen VALUES (?)", (path.relative_to(data).as_posix(),))
                if sample:
                    con.execute("INSERT INTO samples (word, data) VALUES (?, ?)", (word, json.dumps(sample)))
                    learned += 1
            if i % 25 == 0 or i == len(new):
                print(f"Learning pictures: {i}/{len(new)} checked, {learned} learned")


learn_dataset()

app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")
