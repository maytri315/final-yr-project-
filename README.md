# Sign ⇄ Speech Translator

Needs Python 3.11 or 3.12 and internet on first run (model download).

    pip install -r requirements.txt
    uvicorn app:app --reload

Open http://localhost:8000 in Chrome. Signs are stored in signs.db.
There is no login, so do not put this on a public server as it is.

## Training from the ISL sentence videos
The sentence videos and the `marathi-English_ISLgloss1.xlsx` gloss sheet are
used to build temporal hand/face landmark templates. After adding or changing
the `.MOV` files or spreadsheet, run:

    .venv\Scripts\python.exe train_isl.py

Training downloads the MediaPipe landmark models on its first run and saves
the templates in `models/isl_sequences.json`. Reload the page to load them.
the sign-to-text camera then matches sequences and outputs their ISL gloss.
Use the recognition-mode selector to switch back to individually taught signs.
In Text → Sign, enter an exact English or Marathi sentence from the gloss
spreadsheet (or its ISL gloss) to animate its learned hand/face landmarks on
the canvas. Other text continues to use individually taught signs.
This is template matching, not a general-purpose neural network; each sentence
needs representative video examples for reliable recognition.

The source videos and gloss spreadsheet are not included in this repository.
To train sentence templates, download the dataset separately and place the
`.MOV` files and spreadsheet under `dataset/`. The generated templates and
`signs.db` are local data and are not tracked by Git.

## Teaching from pictures
Put them in dataset/<word>/ (dataset/hello/1.jpg) and restart the server. Only new pictures are processed.
A sign deleted in the app is not relearned; delete signs.db to rebuild everything (camera recordings are lost too).

## Training ASL letters from Kaggle photos
Install dependencies, then run:

    .venv\Scripts\python.exe train_asl.py

The script downloads the public `grassknoted/asl-alphabet` dataset through
KaggleHub, extracts hand landmarks from up to 80 images per letter (A–Z), and
stores those samples in `signs.db`. Refresh the app and choose **Individual
signs** to recognize letters. The `del`, `nothing`, and `space` classes are
not imported; still images also cannot teach the motion in J and Z reliably.
