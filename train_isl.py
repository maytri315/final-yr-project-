"""Extract sentence-level Indian Sign Language templates from the dataset videos."""
import json
import posixpath
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import cv2
from PIL import Image

from app import ROOT, features, load_models

DATASET = ROOT / "dataset"
SAMPLE_SECONDS = 0.5
MIN_FRAMES = 4
NAMESPACES = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "relationships": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def read_sentence_labels(path: Path) -> dict[int, dict[str, str]]:
    with ZipFile(path) as workbook:
        book = ET.fromstring(workbook.read("xl/workbook.xml"))
        relationships = ET.fromstring(workbook.read("xl/_rels/workbook.xml.rels"))
        targets = {item.attrib["Id"]: item.attrib["Target"] for item in relationships}
        sheet = book.find("main:sheets/main:sheet", NAMESPACES)
        if sheet is None:
            raise ValueError(f"No worksheet found in {path}")
        target = targets[sheet.attrib[f"{{{NAMESPACES['relationships']}}}id"]]
        sheet_path = posixpath.normpath(posixpath.join("xl", target))
        shared_strings = []
        if "xl/sharedStrings.xml" in workbook.namelist():
            strings = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
            shared_strings = [
                "".join(text.text or "" for text in item.findall(".//main:t", NAMESPACES))
                for item in strings.findall("main:si", NAMESPACES)
            ]
        rows = ET.fromstring(workbook.read(sheet_path))

        def cell_text(cell: ET.Element) -> str:
            if cell.attrib.get("t") == "inlineStr":
                return "".join(text.text or "" for text in cell.findall(".//main:t", NAMESPACES))
            value = cell.find("main:v", NAMESPACES)
            if value is None or value.text is None:
                return ""
            if cell.attrib.get("t") == "s":
                return shared_strings[int(value.text)]
            return value.text

        labels = {}
        for row in rows.findall(".//main:sheetData/main:row", NAMESPACES):
            values = {}
            for cell in row.findall("main:c", NAMESPACES):
                column = re.match(r"[A-Z]+", cell.attrib["r"])
                if column:
                    values[column.group()] = cell_text(cell).strip()
            try:
                serial = int(float(values.get("A", "")))
            except ValueError:
                continue
            english, marathi, gloss = (values.get(column, "") for column in ("B", "C", "D"))
            if gloss:
                labels[serial] = {"english": english, "marathi": marathi, "gloss": gloss}
        return labels


def video_serial(path: Path) -> int | None:
    match = re.match(r"\s*(\d+)\b", path.stem)
    return int(match.group(1)) if match else None


def extract_sequence(path: Path) -> list[list[float]]:
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise ValueError("OpenCV could not open this video")
    fps = video.get(cv2.CAP_PROP_FPS) or 25
    interval = max(1, round(fps * SAMPLE_SECONDS))
    sequence = []
    frame_index = 0
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if frame_index % interval == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                image.thumbnail((1280, 1280))
                sample = features(image)
                if sample is not None:
                    sequence.append(sample)
            frame_index += 1
    finally:
        video.release()
    return sequence


def train() -> list[dict]:
    spreadsheets = sorted(DATASET.glob("**/*.xlsx"))
    if len(spreadsheets) != 1:
        raise ValueError(f"Expected one gloss spreadsheet under {DATASET}, found {len(spreadsheets)}")
    labels = read_sentence_labels(spreadsheets[0])
    videos = sorted(DATASET.glob("**/*.MOV"))
    if not videos:
        raise ValueError(f"No .MOV videos found under {DATASET}")

    load_models()
    templates = []
    failures = []
    unlabeled = []
    for index, path in enumerate(videos, 1):
        serial = video_serial(path)
        if serial not in labels:
            unlabeled.append(path.name)
            continue
        try:
            samples = extract_sequence(path)
        except Exception as error:
            failures.append(f"{path.name}: {error}")
            continue
        if len(samples) < MIN_FRAMES:
            failures.append(f"{path.name}: only {len(samples)} hand-present frames found")
            continue
        sentence = labels[serial]
        templates.append({
            "label": sentence["gloss"],
            "english": sentence["english"],
            "marathi": sentence["marathi"],
            "samples": samples,
        })
        if index % 10 == 0 or index == len(videos):
            print(f"Processed {index}/{len(videos)} videos; {len(templates)} templates")

    if failures:
        raise ValueError("Some videos could not be trained:\n" + "\n".join(failures))
    if unlabeled:
        raise ValueError("Videos without spreadsheet gloss labels:\n" + "\n".join(unlabeled))
    if not templates:
        raise ValueError("No usable sentence templates were extracted")
    return templates


def main() -> int:
    try:
        templates = train()
        destination = ROOT / "models" / "isl_sequences.json"
        destination.parent.mkdir(exist_ok=True)
        temporary = destination.with_suffix(".json.part")
        temporary.write_text(json.dumps(templates, separators=(",", ":")), encoding="utf-8")
        temporary.replace(destination)
        print(f"Saved {len(templates)} sentence templates to {destination}")
        return 0
    except Exception as error:
        print(f"Training failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
