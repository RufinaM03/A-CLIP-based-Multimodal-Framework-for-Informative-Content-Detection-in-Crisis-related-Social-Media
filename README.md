# 📌 Multimodal Informative Content Classification using CLIP

## 🚀 Overview

This project implements a **multimodal classification system** that predicts whether a social media post is **informative or not informative** by leveraging both **text and image data**.

The model uses **CLIP (Contrastive Language–Image Pretraining)** for feature extraction and a **Logistic Regression classifier** for final prediction.

---

## 🧠 Motivation

During disaster events, social media platforms like Twitter contain a mix of useful and irrelevant information. Identifying **informative content** is crucial for:

* Disaster response systems
* Situational awareness
* Humanitarian aid coordination

This project demonstrates how **multimodal learning (text + image)** improves classification performance over text-only approaches.

---

## 🏗️ Methodology

### 🔹 Pipeline

```
Text + Image → CLIP → Embeddings → Feature Fusion → Classifier → Prediction
```

### 🔹 Steps

1. Load and preprocess dataset
2. Extract embeddings using CLIP
3. Concatenate text and image features
4. Train Logistic Regression classifier
5. Evaluate using Accuracy and F1-score
6. Compare with text-only BERT baseline

---

## 📂 Dataset

### 📊 Dataset Used

* **CrisisMMD Dataset**
* Multimodal Twitter data from real disaster events

### 📁 Structure

```
CrisisMMD_v2.0/
│
├── annotations/        # TSV files with labels
├── data_image/         # Images (nested by event/date)
│   ├── california_wildfires/
│   ├── hurricane_harvey/
│   └── ...
```

### 📌 Key Details

* Total samples: ~17,888
* Modalities: Text + Image
* Task: Binary classification

  * Informative (1)
  * Not Informative (0)

---

## ⚙️ Implementation

* Framework: Python
* Libraries:

  * `transformers` (CLIP, BERT)
  * `torch`
  * `scikit-learn`
  * `pandas`, `numpy`
  * `matplotlib`

---

## 📓 Project Structure

```
Project_CLIP/
│
├── Untitled.ipynb          # Main implementation notebook
├── Model_Verions/          # Saved models
├── X_clip.npy              # CLIP features (optional)
├── y.npy                   # Labels
└── README.md
```

---

## 📊 Results

The multimodal CLIP-based model outperforms the text-only baseline:

| Model     | Modality     | Performance |
| --------- | ------------ | ----------- |
| BERT      | Text only    | Moderate    |
| CLIP + LR | Text + Image | Higher      |

✔ Multimodal learning improves classification
✔ Visual context enhances prediction accuracy

---

## 🔬 Ablation Study

We evaluate:

* Text-only (BERT)
* Image-only (CLIP)
* Multimodal (CLIP)

👉 Multimodal model performs best due to complementary information.

---

## 📈 Evaluation Metrics

* Accuracy
* F1 Score
* Confusion Matrix

---

## 💾 Model Saving

Trained model is saved using:

```
joblib → clip_classifier.pkl
```

---

## ⚠️ Notes

* CLIP is used as a **feature extractor**, not a classifier
* Logistic Regression performs the final classification
* Dataset preprocessing includes balancing for fair training

---

## 🚀 Future Work

* Use advanced fusion (attention-based)
* Fine-tune CLIP model
* Real-time disaster monitoring system
* Deploy as web application

---

## 🤝 Contributions

This project is developed as part of coursework on:

* Multimedia Mining
* Social Media Analytics

---

## 📌 How to Run

1. Install dependencies
2. Open `Untitled.ipynb`
3. Run cells sequentially

---

## ⭐ Acknowledgements

* CrisisMMD Dataset
* OpenAI CLIP Model
* HuggingFace Transformers

---

## 📬 Contact

For queries or improvements, feel free to reach out.
