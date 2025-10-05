# 🌌 ExoVision

An interactive web app that uses a trained machine learning model to \*\*classify exoplanet candidates\*\* from NASA’s \*\*Kepler\*\*, \*\*K2\*\*, and \*\*TESS\*\* missions.

This tool allows users to input planetary and stellar parameters to predict whether a candidate is likely a \*\*confirmed planet\*\*, \*\*false positive\*\*, or \*\*candidate\*\* — based on patterns learned from NASA’s open-source exoplanet datasets.

---

## 🚀 Features

\* 🪐 Trained on combined Kepler, K2, and TESS datasets

\* 🧠 Machine Learning–based classification model

\* ⚙️ Real-time predictions through an interactive web interface

\* 🌍 Deployed on Render

---

\## 🧰 Tech Stack


\* \*\*Python\*\*

\* \*\*scikit-learn\*\*

\* \*\*pandas\*\*, \*\*numpy\*\*

\* \*\*joblib\*\*

\* \*\*Streamlit\*\*



---



\## 🧠 How It Works



1\. \*\*Data Processing\*\* – Cleaned and unified exoplanet datasets by dropping columns with >50% missing values.

2\. \*\*Feature Engineering\*\* – Normalized and encoded input features.

3\. \*\*Model Training\*\* – LightGBM trained on labeled NASA data.

4\. \*\*Deployment\*\* – Model and preprocessing pipeline exported as `.pkl` files and served via Flask.



---



\## 🌍 Live Demo



🔗 \[Add your app link here after deployment]



---



\## 📦 Setup



Clone the repository and install dependencies:



```bash

git clone https://github.com/yourusername/exoplanet-classifier.git

cd exoplanet-classifier

pip install -r requirements.txt

```



Run the app:



```bash

streamlit run app.py

```



\## 🧩 Author



Developed as part of a \*\*NASA Space Apps Challenge 2025\*\* exploring exoplanet classification and AI-assisted discovery.



---

