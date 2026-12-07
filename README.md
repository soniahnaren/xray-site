# Chest X-ray triage

A website where you upload chest X-rays and get, for each one: a class (normal, pneumonia, TB or COVID-19), a confidence score, a heat map of where the model looked, and a **worklist sorted so the scans most likely to be abnormal come first**.

This is a research and learning project, not a medical device. It supports a doctor. It does not replace one.

## How OpenCV is used

| Step | OpenCV call |
|---|---|
| Decode PNG/JPG/16-bit scans | `cv2.imdecode` |
| Reject non-X-rays (colour photos, screenshots, tiny or blank images) | channel and std checks in `triage/pipeline.py` |
| Contrast enhancement | `cv2.createCLAHE` |
| Resize | `cv2.resize` (INTER_AREA) |
| Training augmentation | `cv2.warpAffine` (small rotation, scale, shift) |
| Run the network | `cv2.dnn.readNetFromONNX` and `net.forward` (no PyTorch on the server) |
| Heat map | CAM resized with `cv2.resize`, coloured with `cv2.applyColorMap(COLORMAP_JET)` and blended |

The same `prepare()` and `normalize()` functions are used in training and serving, so the model sees identical input in both.

**About the heat map.** DenseNet ends with global average pooling and one linear layer. For that design, Grad-CAM reduces to CAM: the classifier weights multiplied by the last feature map. The export script saves that feature map as a second ONNX output and the weights as `cam_weights.npy`, so OpenCV can draw the heat map without computing gradients.

## Layout

```
public/index.html        the website (static)
api/index.py             Flask API: GET /api/health, POST /api/predict
triage/pipeline.py       all OpenCV code and the result logic
training/train.py        fine-tune DenseNet121, calibrate, export ONNX
training/evaluate.py     test on a different dataset through the same OpenCV code
model/                   put model.onnx, labels.json, cam_weights.npy here
tests/                   pytest (uses a throwaway random model, never shipped)
```

## 1. Run it locally

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python api/index.py                                    # http://127.0.0.1:5000
```

Without a model the page shows a banner and uploads are disabled. It never makes up results.

## 2. Train the model (Colab, free GPU)

1. Collect labelled data into this layout (one folder per class, `normal` is required):

   ```
   data/train/normal  data/train/pneumonia  data/train/tb  data/train/covid
   data/val/...       data/test/...
   ```

   Public sources: the Kaggle "Chest X-Ray Images (Pneumonia)" set, the Montgomery and Shenzhen TB sets, and the Kaggle "COVID-19 Radiography Database". Check each licence and terms of use.

2. In Colab (Runtime, then GPU), upload this folder and run:

   ```bash
   !pip install torch torchvision scikit-learn opencv-python-headless onnx
   !python training/train.py --data data --out model --epochs 8
   ```

3. Download the `model/` folder it creates and put it in this project. `train.py` also checks that OpenCV reproduces PyTorch's output on the exported file, and refuses to finish if it does not.

4. Test on data from a different source:

   ```bash
   python training/evaluate.py --data external_data --model model
   ```

### Read this before trusting any score

- **Split by patient**, not by image. Otherwise test scores are inflated.
- **Different classes from different datasets is a trap.** If every TB image comes from one hospital and every normal image from another, the model can learn the hospital (scanner, borders, text markers) instead of the disease and still score very well. Mix sources inside each class when you can. Use `evaluate.py` on an outside set: a large drop means the model learned shortcuts.
- Look at the heat maps. If they sit on corners or text, the model is cheating. The site warns when the strongest focus is on the image edge.
- The confidence shown is calibrated with temperature scaling on the validation set. Below 60% the site says "ask a human" and never ranks the scan as routine.
- Put the numbers (per-class recall, confusion matrix, external test result) in your report, including the weak ones.

## 3. Tests

```bash
pip install pytest onnx
pytest -q tests
```

## 4. Deploy to Vercel

```bash
npm i -g vercel
vercel            # first run: log in and accept defaults
vercel --prod
```

Vercel detects the Flask app in `api/index.py` and serves `/api/*` from it; `vercel.json` includes `triage/` and `model/` in it. `model.onnx` for DenseNet121 is about 30 MB, which fits Vercel's function size limit together with OpenCV and NumPy. Vercel rejects request bodies above about 4.5 MB, so the page shrinks each image to at most 1024 px in the browser before upload. The model only looks at 224 px, so this loses nothing it uses.

If you outgrow Vercel (bigger models, many users), run the same Flask app on Render, Railway or a Hugging Face Space and point `API` in `public/index.html` to it.

## Privacy

Images are decoded and processed in memory and never written to disk or logged. Even so, do not upload real patient scans to a hosted copy unless you are allowed to. For the capstone, use public datasets only.

## Known limits

- Classes are mutually exclusive. A scan with two conditions gets one label.
- Only PNG, JPG, BMP, WebP and TIFF. DICOM must be exported first.
- The "is this an X-ray" check is a simple heuristic. A grayscale photo of something else can pass.
- The heat map explains the model, not the patient. It can look convincing and still be wrong.
- The heat map text follows the radiology convention: the left of the image is the patient's right.
