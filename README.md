🎮 Game Popularity ForecastA machine learning web application that predicts a video game's popularity score based on key attributes such as genre, platform, price, and critic/user review scores. Built using Scikit-Learn, LightGBM, and an interactive Gradio web interface.✨ Features📊 Popularity Score Prediction: Estimates a game's expected popularity score from pre-release and post-release metadata.⚡ Gradient Boosting Pipeline: Powered by LightGBM and Scikit-Learn preprocessing pipelines for fast, accurate inference.🌐 Interactive Gradio Web App: Clean, browser-based UI (game_popularity_app.py) allowing users to tweak game parameters and view predictions in real time.📓 Reproducible ML Workflow: Full exploratory data analysis (EDA), feature engineering, model training, and evaluation documented in Game_Popularity_Forecasting_Fixed.ipynb.🛠️ Tech StackComponentTechnologyLanguagePython 3Machine LearningScikit-Learn, LightGBMData ProcessingPandas, NumPyWeb InterfaceGradioEnvironmentJupyter Notebook📁 Project StructureGame-Popularity-Forecast/
├── Game_Popularity_Forecasting_Fixed.ipynb   # EDA, feature engineering & model training notebook
├── game_popularity_app.py                    # Interactive Gradio web application
├── requirements.txt                          # Python dependencies
├── LICENSE                                   # Repository license
└── README.md                                 # Project documentation
🚀 Getting Started1. Clone the Repositorygit clone https://github.com/UndefineBehaviour/Game-Popularity-Forecast.git
cd Game-Popularity-Forecast
2. Create a Virtual Environment (Optional)python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
3. Install Dependenciespip install -r requirements.txt
4. Run the Gradio Web Apppython game_popularity_app.py
Once started, open the local URL printed in the terminal (typically http://127.0.0.1:7860) in your web browser.📓 Exploring the NotebookTo inspect the dataset preprocessing, feature importance, and model evaluation metrics:jupyter notebook Game_Popularity_Forecasting_Fixed.ipynb
📄 LicenseThis project is licensed under the terms of the LICENSE file included in the repository.
