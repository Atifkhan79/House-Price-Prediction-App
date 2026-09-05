# 🏠 California House Price Predictor

An end-to-end Machine Learning web application that predicts California house prices in real time, combining a trained regression model with a full-stack web interface.

---

## 📌 Problem Statement

Estimating property prices manually is inconsistent and time-consuming, as it depends on multiple factors like income levels, location, and household density. This project solves that by using a data-driven regression model to predict house prices instantly based on key housing and demographic features.

---

## 🚀 Live Features

- 🔢 **Real-time price prediction** via a REST API
- 📊 Trained on the **California Housing Census dataset**
- 🎯 Returns predicted price **with a confidence range**, not just a single number
- 🖥️ Clean, animated, data-dashboard-style front end
- ⚡ Lightweight FastAPI backend with automatic docs (`/docs`)

---

## 🛠️ Tech Stack

| Layer          | Technology                          |
|----------------|---------------------------------------|
| ML Model       | Random Forest Regressor (scikit-learn) |
| Backend/API    | FastAPI, Python                      |
| Frontend       | HTML, CSS, JavaScript (no framework/build step) |
| Data           | California Housing Dataset (sklearn) |
| Model Storage  | joblib                               |

---

## 🧠 ML Workflow

1. **Data Exploration (EDA)** — analyzed feature distributions and correlations (`explore.py`)
2. **Feature Selection** — MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude
3. **Model Training** — trained a Random Forest Regressor on the dataset (`train.py`)
4. **Model Serving** — exposed predictions through a FastAPI `/predict` endpoint
5. **Frontend Integration** — connected the UI to the API for real-time results

---

## 📂 Project Structure

```
house-price-app/
├── explore.py            # Data exploration & EDA
├── train.py               # Model training script
├── main.py                 # FastAPI backend (API + serves UI)
├── static/index.html   # Front-end interface
└── requirements.txt
```

---

## ⚙️ How to Run

```bash
pip install -r requirements.txt

# Train the model
python train.py

# Start the API + UI
uvicorn main:app --reload
```

Visit https://house-price-prediction-app-nf1u.onrender.com  to use the app.

**API Endpoints**
- `GET /` → Web UI
- `POST /predict` → Returns predicted price + confidence range
- `GET /health` → Model health/status check

---

## 💡 Key Skills Demonstrated

- End-to-end ML pipeline: EDA → feature engineering → model training → deployment
- REST API design with FastAPI
- Full-stack integration (ML model ↔ backend ↔ frontend)
- Clean project structuring and documentation

---

## 📈 Future Improvements

- Add model performance metrics (R², RMSE) to the UI
- Support additional regression models for comparison
- Deploy live using Docker/Render/Vercel

## Atif khan 
Portfolio Link : https://atifkhan7portfolio.netlify.app/
