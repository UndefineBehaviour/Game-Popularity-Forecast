# 🎮 Game Popularity Forecasting

A Gradio app that trains a regression model (RandomForest / LightGBM) to predict a
game's popularity score from its genre, platform, price, reviews, and marketing spend —
then lets you run single or batch predictions from the browser.

## Features
- One-click **synthetic dataset generator** — try the whole app with zero external data.
- **Explore Data** tab: summary stats, popularity distribution, correlation heatmap.
- **Train & Evaluate** tab: compares RandomForest vs. LightGBM side-by-side (RMSE / MAE / R²),
  optional hyperparameter tuning via `RandomizedSearchCV`, feature importance chart.
- **Predict Single Game** and **Batch Predict** (CSV in, CSV of predictions out).

## Setup

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
python game_popularity_app.py
```

Then open the local URL it prints (usually `http://127.0.0.1:7860`) in your browser.

> **Note:** the very first run may pause for up to a minute while matplotlib builds a
> one-time font cache. This is normal — let it finish rather than stopping the process.

## Usage
1. **Get Data** — generate a synthetic sample CSV, or upload your own with columns:
   `genre, platform, price_usd, developer_reputation, critic_score, user_score,
   marketing_spend_k, release_month, multiplayer, hours_played_avg, franchise, popularity_score`
2. **Explore Data** — sanity-check the dataset before training.
3. **Train & Evaluate** — upload the training CSV and click Train.
4. **Predict Single Game** / **Batch Predict** — get predictions from the trained model.

## Also included
- `Game_Popularity_Forecasting_Fixed.ipynb` — the same app as a notebook, for Jupyter/Colab.

## License
MIT (or your preference — edit this section).
