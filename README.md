# Project 3 — Face Detection with OpenCV 👤

Detects human faces in a photo and draws a box around each one, using
**OpenCV** and a pretrained **Haar Cascade** detector — no training required.

🔗 **Live app:** https://face-detection-aiml-3.streamlit.app/

## What This Project Does
- **Face Detection** (this project) answers *"is there a face here, and where?"*
- **Face Recognition** (different, harder problem) answers *"whose face is this?"*

Workflow: `Image → Convert to Grayscale → Run Detector → Get Face Coordinates → Draw a Box Around Each Face`

## File Structure
```
project3_face_detection/
├── app.py                                # Streamlit web app
├── project3_face_detection.ipynb          # Jupyter notebook version
├── requirements.txt
├── runtime.txt                            # pins Python 3.11 for Streamlit Cloud
└── README.md
```

## Setup (Local)
```bash
cd project3_face_detection
python -m venv venv
venv\Scripts\activate          # on Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## How to Run

### Option A — Streamlit web app
```bash
streamlit run app.py
```
Opens at `http://localhost:8501`. Upload any photo with one or more faces
and it draws a box around each detection, with sliders to tune sensitivity.

### Option B — Jupyter notebook
```bash
jupyter notebook
```
Open `project3_face_detection.ipynb` and run cells top to bottom.

## How It Works
1. Load OpenCV's pretrained `haarcascade_frontalface_default.xml` detector
2. Convert the image to grayscale (Haar Cascades work on grayscale, not color)
3. Run `detectMultiScale()`, which scans the image at multiple sizes and returns
   each face as `(x, y, width, height)`
4. Draw a rectangle around each detected face
5. Convert back from OpenCV's BGR color order to RGB before displaying

**Key parameters:**
- `scaleFactor` — how much the image shrinks per scan step; smaller = more thorough but slower
- `minNeighbors` — how many overlapping detections are needed to confirm a face; higher = fewer false positives, but may miss real faces

## Known Limitations
Haar Cascades are an older (2001) technique and will occasionally produce
**false positives** — detecting a "face" in a shadow, clothing fold, or
background pattern that isn't actually a person — especially in group
photos. Raising `minNeighbors` (in the app's sidebar slider) reduces this,
but doesn't eliminate it completely. For production-grade accuracy, a
modern deep-learning detector (like OpenCV's **YuNet**, built on a neural
network) is the recommended upgrade — much higher accuracy, far fewer
false positives.

## Deployment Notes (OpenCV 5 compatibility)
This project was built and deployed after OpenCV 5.0 was released, which
restructured a few things:
- **`CascadeClassifier` requires `opencv-contrib-python`** (not plain
  `opencv-python`) — Haar/HOG detectors were moved into the contrib module.
- **`cv2.data.haarcascades` is unreliable on OpenCV 5+** — this project
  downloads the cascade XML file directly from OpenCV's GitHub instead of
  relying on the bundled path.
- **Streamlit Cloud needs a pinned Python version** (`runtime.txt` →
  `python-3.11`), since some dependency wheels aren't yet published for
  the newest Python versions.
- Deployed using `opencv-contrib-python-headless` (not the GUI version),
  since Streamlit Cloud has no display server.
