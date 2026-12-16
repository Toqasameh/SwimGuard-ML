# 🏊 Swimmer Stability Analysis & Early Distress Detection

Analyse underwater pool images, measure how stable a swimmer's posture is, and detect
swimmers in **distress** early. Three models are trained and compared: **SVM**, **Random Forest** and a **CNN**.

**Dataset:** [Underwater Drowning Detection Dataset](https://figshare.com/articles/dataset/Underwater_Drowning_Detection_Dataset/29497235)
(Alzaabi, Alzaabi & Kohail, 2025) - 640×640 underwater images with YOLO annotations.

## Project files

| File | What it is |
|---|---|
| `swimmer_stability_distress.ipynb` | Main notebook: EDA → stability analysis → preprocessing → SVM / RF / CNN → comparison → deployment |
| `streamlit_app.py` | Web app (upload an image, get the predicted class, distress alert and posture analysis) |
| `utils.py` | Helper code shared by the notebook and the app (cropping, features, CNN, save/load) |
| `requirements.txt` | Python packages |

The notebook creates a `models/` folder (trained models, metrics, plots) that the app reads.

## Quick start

```bash
# 1. Install (Python 3.10 - 3.12 recommended)
pip install -r requirements.txt

# 2. Download the dataset from Figshare and unzip it so you have:
#    datasets/images/{train,val}/*.jpg   and   datasets/labels/{train,val}/*.txt
#    (put the `datasets` folder next to the notebook)

# 3. Open the notebook and run all cells (Kernel → Restart & Run All)
jupyter notebook swimmer_stability_distress.ipynb

# 4. Launch the app
streamlit run streamlit_app.py
```

## How it works

1. **EDA** - class balance, box sizes/shapes, position heat-maps, sample images and crops.
2. **Stability analysis** - posture (horizontal / vertical / diagonal) from box shape, plus an
   *instability score* = how much box shape, depth and size change over 10 consecutive frames.
3. **Preprocessing** - each annotated swimmer is cropped (64×64). Classic models use HOG + colour-histogram
   features; the CNN uses the raw crop. The dataset's own `train`/`val` split is used so that near-identical
   video frames don't leak between train and test.
4. **Models (trained in one `for` loop)** - SVM (RBF), Random Forest, CNN. Class weights handle imbalance.
5. **Metrics** - accuracy, macro precision / recall / F1, per-class report, confusion matrices, and an
   **early-distress** view (all distress classes merged: precision / recall / F1).
6. **Deployment** - models saved to `models/`, reloaded and tested, then served with Streamlit.

## Things you may need to adjust (all in the notebook's config cell)

- **Class names** - read from `data.yaml` if the dataset has one; otherwise generic names (`class_0`, ...) are used.
  Set `CLASS_NAMES = {0: "...", 1: "..."}` if you know the real ones.
- **Distress classes** - detected by keywords (`drown`, `distress`, `struggl`) in the class names. Set `DISTRESS_NAMES`
  explicitly if yours differ. Without distress classes the models still train, but the early-distress metrics and
  the app's alert are skipped.
- **Speed** - `MAX_TRAIN_PER_CLASS` limits samples per class. The CNN trains in minutes on a GPU
  (e.g. free Google Colab) and noticeably slower on CPU.

## Limitations

- The stability analysis uses bounding-box geometry as a proxy; it is a hint, not a diagnosis.
- Models classify one swimmer crop at a time. For full-pool video, pair them with a detector (e.g. YOLO) first.
- This is an educational prototype and **not a substitute for a trained lifeguard**.

## Citation

Alzaabi, H., Alzaabi, S., & Kohail, S. (2025). *Underwater Drowning Detection Dataset* [Data set]. Figshare.
