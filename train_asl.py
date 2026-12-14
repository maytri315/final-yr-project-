"""Import hand-landmark examples for ASL letters from the Kaggle dataset."""
import json
import random
import string
import sys
from contextlib import closing
from pathlib import Path

import kagglehub
from PIL import Image, ImageOps

from app import MAX_PER_WORD, ROOT, db, features, load_models

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DATASET_HANDLE = "grassknoted/asl-alphabet"
MAX_SAMPLES_PER_LETTER = MAX_PER_WORD
BATCH_SIZE = 25
MAX_ATTEMPTS_PER_SAMPLE = 4


def image_files(folder: Path) -> list[Path]:
    return sorted(path for path in folder.iterdir()
                  if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def find_letter_folders(root: Path) -> dict[str, Path]:
    folders = {}
    for letter in string.ascii_uppercase:
        candidates = [path for path in root.rglob(letter) if path.is_dir() and path.name == letter]
        candidates.sort(key=lambda path: len(image_files(path)), reverse=True)
        if not candidates or not image_files(candidates[0]):
            raise ValueError(f"No training images found for letter {letter} under {root}")
        folders[letter] = candidates[0]
    return folders


def train() -> int:
    dataset_root = Path(kagglehub.dataset_download(DATASET_HANDLE))
    folders = find_letter_folders(dataset_root)
    load_models()
    rng = random.Random(42)
    added = 0
    no_hand = 0
    con = db()
    try:
        con.execute("CREATE TABLE IF NOT EXISTS seen (path TEXT PRIMARY KEY)")
        seen = {row[0] for row in con.execute("SELECT path FROM seen")}
        pending = []

        def save_batch() -> None:
            if not pending:
                return
            with con:
                con.executemany(
                    "INSERT INTO samples (word, data) VALUES (?, ?)",
                    [(word, json.dumps(sample)) for word, _, sample in pending],
                )
                con.executemany("INSERT OR IGNORE INTO seen (path) VALUES (?)",
                                [(source,) for _, source, _ in pending])
            pending.clear()

        for letter, folder in folders.items():
            word = letter.lower()
            current = con.execute("SELECT COUNT(*) FROM samples WHERE word = ?", (word,)).fetchone()[0]
            remaining = MAX_SAMPLES_PER_LETTER - current
            if remaining <= 0:
                print(f"{letter}: already has {current} samples")
                continue

            paths = image_files(folder)
            rng.shuffle(paths)
            learned = 0
            attempts = 0
            for path in paths:
                source = f"kagglehub/{DATASET_HANDLE}/{path.relative_to(dataset_root).as_posix()}"
                if source in seen:
                    continue
                attempts += 1
                if attempts > remaining * MAX_ATTEMPTS_PER_SAMPLE:
                    break
                try:
                    with Image.open(path) as source_image:
                        image = ImageOps.exif_transpose(source_image).convert("RGB")
                    image.thumbnail((1280, 1280))
                    sample = features(image)
                except Exception as error:
                    print(f"Skipped {path.name}: {error}")
                    continue
                if sample is None:
                    no_hand += 1
                    continue
                pending.append((word, source, sample))
                seen.add(source)
                learned += 1
                added += 1
                if len(pending) >= BATCH_SIZE:
                    save_batch()
                if learned >= remaining:
                    break
            save_batch()
            count = con.execute("SELECT COUNT(*) FROM samples WHERE word = ?", (word,)).fetchone()[0]
            print(f"{letter}: {count} samples stored")
            if count == 0:
                raise ValueError(f"No usable hand images were detected for letter {letter}")

        if added == 0:
            letter_count = con.execute(
                "SELECT COUNT(DISTINCT word) FROM samples WHERE length(word) = 1"
            ).fetchone()[0]
            if not letter_count:
                raise ValueError("No hand examples were detected in the downloaded alphabet photos")
        print(f"Added {added} ASL letter samples; skipped {no_hand} images without detected hands")
        return added
    finally:
        con.close()


if __name__ == "__main__":
    try:
        train()
    except Exception as error:
        print(f"ASL training failed: {error}", file=sys.stderr)
        raise SystemExit(1)
