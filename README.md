# Handwritten Character & Sequence Recognition

Image processing and deep learning pipeline for recognizing handwritten **digits (MNIST)**, **alphabets/characters (EMNIST)**, and **full words & sentences (CRNN with BiLSTM + CTC)**.

## Project Structure

```text
handwritten_character_recognition/
├── data/
│   └── raw/                    # Downloaded MNIST & EMNIST datasets
├── models/
│   ├── mnist_baseline_best.pt  # BaselineCNN checkpoint (MNIST)
│   ├── mnist_cnn_best.pt       # Residual SE-CharCNN checkpoint (MNIST)
│   ├── emnist_balanced_baseline_best.pt
│   ├── emnist_balanced_cnn_best.pt
│   └── crnn_word_best.pt       # HandwritingCRNN (CNN + BiLSTM + CTC)
├── outputs/
│   ├── eda_overview.png        # Dataset distributions & upright sample grids
│   ├── preprocessing_demo.png  # Step-by-step image processing & segmentation
│   ├── training_curves.png     # Loss, accuracy, and CRNN CER curves
│   ├── confusion_matrices.png  # MNIST & EMNIST test confusion matrices
│   ├── model_comparison.png    # BaselineCNN vs CharCNN benchmark
│   ├── crnn_predictions.png    # CRNN word/sentence prediction gallery
│   └── metrics_summary.json    # Complete quantitative test metrics
├── src/
│   ├── config.py               # Paths, vocabularies, hyperparameters
│   ├── preprocessing.py        # Orientation fix, Otsu/adaptive threshold, deskew, segmentation
│   ├── dataset.py              # MNIST/EMNIST loaders & synthetic word/sentence strip generator
│   ├── models.py               # BaselineCNN, CharCNN (Res+SE), HandwritingCRNN + CTC decoders
│   ├── eda.py                  # Dataset audit & preprocessing visualization
│   ├── train.py                # End-to-end training, evaluation & plotting
│   └── predict.py              # Unified inference API & CLI
├── tests/
│   └── test_pipeline.py        # Unit & integration tests
├── web/
│   ├── index.html              # Interactive InkRead handwriting studio UI
│   ├── styles.css              # Modern dark-theme responsive styling
│   └── app.js                  # Canvas drawing, drag-and-drop & API client
├── app.py                      # Local static host & JSON inference API
├── start_app.bat               # One-click Windows launcher
└── requirements.txt
```

## Key Technical Features

1. **Image Processing Pipeline (`src/preprocessing.py`)**:
   - **EMNIST Orientation Correction**: Automatically transposes column-major IDX matrices to upright glyphs.
   - **Automatic Polarity Normalization**: Handles both dark-ink-on-paper and light-ink-on-dark-canvas inputs.
   - **Otsu & Adaptive Thresholding + Speckle Denoising**: Cleans background noise via connected-component area filtering.
   - **Moment-Based Slant Deskewing**: Estimates handwriting shear from second-order central image moments ($\mu_{11}/\mu_{02}$) and deskews glyphs.
   - **Canonical 28×28 Center-of-Mass Normalization**: Aspect-preserving scaling to 20×20 + center-of-mass alignment.
   - **Multi-Line & Word Segmentation**: Horizontal projection line splitting, vertical diacritic merging (`i`, `j`), wide touching-glyph valley splitting, and adaptive word-space gap detection.

2. **Deep Learning Models (`src/models.py`)**:
   - **`BaselineCNN`**: Classic 2-block ConvNet benchmark.
   - **`CharCNN`**: Residual Squeeze-and-Excitation CNN (`ResSEBlock` + dual global avg/max pooling + label smoothing + OneCycleLR).
   - **`HandwritingCRNN`**: Anisotropic CNN feature extractor (height `32 -> 1`, width `W -> W/4`) + 2-layer Bidirectional LSTM + **CTC Loss**, with both greedy and prefix beam-search CTC decoders.

## Usage

### 1. Generate EDA & Preprocessing Audit Plots
```powershell
.venv\Scripts\python.exe -m src.eda
```

### 2. Train & Evaluate All Models (MNIST + EMNIST + CRNN)
```powershell
.venv\Scripts\python.exe -m src.train
```

### 3. Predict via CLI
```powershell
# Recognize a word or sentence image with CRNN (BiLSTM + CTC)
.venv\Scripts\python.exe -m src.predict path\to\word.png --mode crnn

# Segment and recognize multi-character text with EMNIST CharCNN
.venv\Scripts\python.exe -m src.predict path\to\text.png --mode segmented_emnist

# Classify a single digit (MNIST) or character (EMNIST)
.venv\Scripts\python.exe -m src.predict path\to\digit.png --mode mnist
```

### 4. Launch Interactive Web Demo
Double-click `start_app.bat` or run:
```powershell
.venv\Scripts\python.exe app.py
```
Then open `http://127.0.0.1:7861` to draw on the canvas, upload images, or test unseen MNIST/EMNIST samples.
