# 🎮 Game Popularity Forecast

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-9ACD32)
![Gradio](https://img.shields.io/badge/Gradio-Web%20UI-FF7C00)
![License](https://img.shields.io/badge/License-MIT-green)

A machine learning web application that predicts a video game's popularity score based on key attributes such as **genre, platform, price, and critic/user review scores**. Built using **Scikit-Learn**, **LightGBM**, and an interactive **Gradio** web interface.

---

## ✨ Features

- **📊 Popularity Score Prediction:** Estimates a game's expected popularity score from pre-release and post-release metadata.
- **⚡ Gradient Boosting Pipeline:** Powered by **LightGBM** and **Scikit-Learn** preprocessing pipelines for fast, accurate inference.
- **🌐 Interactive Gradio Web App:** Clean, browser-based UI (`game_popularity_app.py`) allowing users to tweak game parameters and view predictions in real time.
- **📓 Reproducible ML Workflow:** Full exploratory data analysis (EDA), feature engineering, model training, and evaluation documented in `Game_Popularity_Forecasting_Fixed.ipynb`.

---

## 🛠️ Tech Stack

| Component | Technology |
| :--- | :--- |
| **Language** | Python 3 |
| **Machine Learning** | Scikit-Learn, LightGBM |
| **Data Processing** | Pandas, NumPy |
| **Web Interface** | Gradio |
| **Environment** | Jupyter Notebook |

---

## 📁 Project Structure

```text
Game-Popularity-Forecast/
├── Game_Popularity_Forecasting_Fixed.ipynb   # EDA, feature engineering & model training notebook
├── game_popularity_app.py                    # Interactive Gradio web application
├── requirements.txt                          # Python dependencies
├── LICENSE                                   # Repository license
└── README.md                                 # Project documentation
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/UndefineBehaviour/Game-Popularity-Forecast.git
cd Game-Popularity-Forecast
```

### 2. Create a Virtual Environment (Optional)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Gradio Web App

```bash
python game_popularity_app.py
```

Once started, open the local URL printed in the terminal (typically `http://127.0.0.1:7860`) in your web browser.

---

## 📓 Exploring the Notebook

To inspect the dataset preprocessing, feature importance, and model evaluation metrics:

```bash
jupyter notebook Game_Popularity_Forecasting_Fixed.ipynb
```

---

## 📄 License

This project is licensed under the terms of the [LICENSE](LICENSE) file included in the repository.
