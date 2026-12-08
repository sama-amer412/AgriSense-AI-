
# AgriSense AI 🌱

AgriSense AI is a machine-learning-based application that combines three intelligent modules for plant and soil analysis.

## Modules

### 1. Leaf Disease Classification
- **Model:** Fine-tuned MobileNetV2
- **Dataset:** PlantDoc
- **Task:** Image Classification
- **Input:** RGB leaf image (224 × 224)
- **Classes:** 27 disease categories
- **Validation Accuracy:** 74.57%
- **Framework:** TensorFlow / Keras

The model identifies potential leaf diseases and provides relevant disease information and suggested management advice.

### 2. Fruit Condition & Ripeness Detection
- **Model:** YOLOv8s
- **Dataset:** CDFRB Fruit Ripeness Dataset
- **Task:** Object Detection
- **Training:** 30 epochs
- **Image Size:** 640 × 640
- **Framework:** Ultralytics YOLO

The model detects individual fruits, identifies their type and ripeness stage, and provides harvest-related information through rule-based post-processing.

### 3. Soil Health Profiling
- **Model:** K-Means Clustering
- **Dataset:** iSDAsoil / AfSIS
- **Task:** Unsupervised Learning
- **Input Features:** 10 soil chemical properties
- **Selected Clusters:** 4
- **Silhouette Score:** 0.2721
- **Davies-Bouldin Index:** 1.3016

The module analyzes soil chemical measurements, identifies four statistical soil profiles, and provides interpretable cluster descriptions based on the original measurements and scientific reference categories.

## Technologies Used

- Python
- Streamlit
- TensorFlow / Keras
- MobileNetV2
- Ultralytics YOLOv8
- Scikit-learn
- NumPy
- Pandas
- Pillow

## Installation

Clone the repository:

```bash
git clone <https://github.com/sama-amer412/AgriSense-AI-.git>
cd machine_project
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Important Notes

- Each module uses its own trained model and inference pipeline.
- The fruit harvest status and ripeness index are generated using predefined rules, not independently trained predictions.
- Soil clusters represent statistical chemical profiles, not definitive soil fertility grades.
- Leaf disease predictions are limited to the 27 categories used during training.
- Model outputs are informational and should not be treated as guaranteed agricultural diagnoses or recommendations.
