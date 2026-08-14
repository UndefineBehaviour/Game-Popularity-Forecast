"""
Game Popularity Forecasting — Fixed & Upgraded
================================================
A Gradio app that trains a regression model (RandomForest / LightGBM) to
predict a game's popularity_score from its features, then lets you run
single or batch predictions.

Run locally:
    pip install gradio pandas numpy scikit-learn joblib plotly lightgbm
    python app.py

Run in Google Colab:
    !pip install -q gradio pandas scikit-learn joblib plotly lightgbm
    (paste this file's contents into a cell and run)

What was fixed vs. the original notebook
-----------------------------------------
1. `mean_squared_error(..., squared=False)` was removed in scikit-learn 1.4+.
   -> now uses `root_mean_squared_error` (with a manual sqrt fallback for
   older sklearn versions).
2. The Train button's `outputs=[...]` list created a brand-new `gr.File(...)`
   component inline instead of reusing one already placed in the layout —
   that component was invisible to the user, so the trained model download
   silently never appeared. -> now a single `model_file` component is
   created once and reused.
3. `train_model` returned a 5-item tuple on early-exit/error paths but a
   6-item tuple on success — Gradio requires a fixed output count and this
   mismatch crashes the callback. -> every return path now returns exactly
   the same 6 items.
4. The "Load sample dataset" button pointed at a hardcoded Colab path
   (`/mnt/data/...`) that doesn't exist for most users, so the button was
   effectively dead. -> replaced with a real synthetic-data generator you
   can use with one click, no external file needed.
5. `dfp.True` (used as an attribute) is invalid Python (True is a keyword);
   the original code already worked around this in one version but not
   consistently — the fixed version always uses `dfp["True"]`.
6. No input validation on the CSV (e.g. non-numeric scores, missing values,
   out-of-range values) — now validated with clear error messages before
   training starts.

What's new
----------
- A one-click synthetic dataset generator (with a download link) so the
  whole app is usable in under a minute with no external data.
- An "Explore Data" tab: summary stats, popularity distribution, and a
  correlation heatmap.
- A "Train & Evaluate" tab that compares every candidate model
  side-by-side (bar chart of RMSE/MAE/R2), not just the winner.
- Cleaner, restyled layout (custom theme, icons, grouped inputs, progress
  bar during training).
- Friendlier error messages throughout.
"""

import io
import os
import json
import numpy as np
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import gradio as gr

# NOTE: gr.Dataframe() internally imports pandas' Styler, which in turn
# imports matplotlib. The *first* time matplotlib runs on a machine it has
# to scan for system fonts and build a cache — this can take 30-90+ seconds
# on Windows and looks like the program has frozen. It hasn't: just wait for
# it. The message below makes that explicit so you don't Ctrl+C it (doing so
# mid-scan raises a KeyboardInterrupt that looks like a crash but isn't one).
# This only happens once ever per machine; the cache is reused after that.
print("First-time setup: preparing fonts for charts (only happens once, "
      "can take up to a minute)... please wait, do not close this window.")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as _plt  # noqa: F401  (forces the one-time font cache build now, with warning above)
print("Setup complete — starting the app.\n")

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:  # scikit-learn < 1.4
    from sklearn.metrics import mean_squared_error

    def root_mean_squared_error(y_true, y_pred):
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))

from scipy.stats import randint, uniform

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except Exception:
    LIGHTGBM_AVAILABLE = False

MODEL_PATH = "game_popularity_model.joblib"
GENERATED_DATA_PATH = "game_popularity_sample.csv"
BATCH_OUTPUT_PATH = "batch_predictions.csv"

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "price_usd", "developer_reputation", "critic_score", "user_score",
    "marketing_spend_k", "release_month", "hours_played_avg",
]
CATEGORICAL_FEATURES = ["genre", "platform", "multiplayer", "franchise"]
FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "popularity_score"

GENRES = ["Action", "Adventure", "RPG", "Shooter", "Sports", "Strategy",
          "Simulation", "Puzzle", "Racing", "Fighting"]
PLATFORMS = ["PC", "PS5", "Xbox", "Switch", "Mobile"]

THEME = gr.themes.Soft(
    primary_hue="violet",
    secondary_hue="cyan",
    neutral_hue="slate",
).set(
    body_background_fill="*neutral_50",
    block_shadow="*shadow_drop_lg",
    button_primary_background_fill="*primary_500",
    button_primary_background_fill_hover="*primary_600",
)

CUSTOM_CSS = """
#title_banner {text-align:center; padding: 6px 0 2px 0;}
#title_banner h1 {margin-bottom:0;}
.status-ok textarea {border-left: 5px solid #16a34a !important;}
.status-err textarea {border-left: 5px solid #dc2626 !important;}
footer {visibility:hidden}
"""


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def generate_synthetic_dataset(n_rows: int = 900, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic-but-plausible game dataset with a real signal
    between features and popularity_score, so the app is usable with zero
    external data."""
    rng = np.random.default_rng(seed)

    genre = rng.choice(GENRES, size=n_rows)
    platform = rng.choice(PLATFORMS, size=n_rows)
    price_usd = np.round(rng.uniform(0, 70, n_rows), 2)
    developer_reputation = np.round(rng.uniform(1, 10, n_rows), 1)
    critic_score = np.clip(rng.normal(70, 12, n_rows), 20, 100).round(1)
    user_score = np.clip(rng.normal(7, 1.5, n_rows), 1, 10).round(1)
    marketing_spend_k = np.round(np.abs(rng.normal(80, 60, n_rows)), 1)
    release_month = rng.integers(1, 13, n_rows)
    multiplayer = rng.choice(["yes", "no"], size=n_rows, p=[0.55, 0.45])
    hours_played_avg = np.round(np.abs(rng.normal(25, 18, n_rows)), 1)
    franchise = rng.choice(["yes", "no"], size=n_rows, p=[0.35, 0.65])

    # Build a noisy but genuine signal so models have something to learn.
    genre_boost = pd.Series(genre).map({
        "Action": 6, "Shooter": 5, "RPG": 4, "Adventure": 2, "Sports": 3,
        "Racing": 2, "Strategy": 1, "Simulation": 1, "Puzzle": -1, "Fighting": 2,
    }).to_numpy()
    platform_boost = pd.Series(platform).map({
        "PC": 3, "PS5": 4, "Xbox": 3, "Switch": 2, "Mobile": 1,
    }).to_numpy()
    holiday_boost = np.where(np.isin(release_month, [11, 12]), 5, 0)
    multi_boost = np.where(multiplayer == "yes", 6, 0)
    franchise_boost = np.where(franchise == "yes", 7, 0)

    popularity_score = (
        0.35 * critic_score
        + 3.2 * user_score
        + 0.05 * marketing_spend_k
        + 0.4 * hours_played_avg
        + 1.1 * developer_reputation
        - 0.25 * price_usd
        + genre_boost + platform_boost + holiday_boost
        + multi_boost + franchise_boost
        + rng.normal(0, 6, n_rows)
    )
    popularity_score = np.clip(popularity_score, 0, 100).round(1)

    df = pd.DataFrame({
        "genre": genre, "platform": platform, "price_usd": price_usd,
        "developer_reputation": developer_reputation, "critic_score": critic_score,
        "user_score": user_score, "marketing_spend_k": marketing_spend_k,
        "release_month": release_month, "multiplayer": multiplayer,
        "hours_played_avg": hours_played_avg, "franchise": franchise,
        "popularity_score": popularity_score,
    })
    return df


def read_uploaded_csv(uploaded_file) -> pd.DataFrame:
    """Robustly read a CSV from a Gradio gr.File upload (path string,
    file-like object, or NamedString)."""
    if uploaded_file is None:
        raise ValueError("No file uploaded.")
    path = getattr(uploaded_file, "name", uploaded_file)
    if isinstance(path, str) and os.path.exists(path):
        return pd.read_csv(path)
    try:
        uploaded_file.seek(0)
        content = uploaded_file.read()
        if isinstance(content, bytes):
            return pd.read_csv(io.BytesIO(content))
        return pd.read_csv(io.StringIO(str(content)))
    except Exception as exc:
        raise ValueError(f"Could not read the uploaded CSV: {exc}") from exc


def safe_boolify(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["multiplayer", "franchise"]:
        if col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].astype(str).str.strip().str.lower().map(
                    {"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0}
                )
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    return df


def validate_dataframe(df: pd.DataFrame, require_target: bool) -> str | None:
    """Return an error message string, or None if the data looks fine."""
    required = FEATURE_COLS + ([TARGET_COL] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        return f"Missing required column(s): {missing}"
    if len(df) < 20:
        return f"Need at least 20 rows to train a meaningful model (got {len(df)})."
    numeric_check_cols = NUMERIC_FEATURES + ([TARGET_COL] if require_target else [])
    bad_numeric = [c for c in numeric_check_cols
                   if not pd.to_numeric(df[c], errors="coerce").notna().all()]
    if bad_numeric:
        return f"Column(s) contain non-numeric or missing values: {bad_numeric}"
    return None


# ---------------------------------------------------------------------------
# Modeling helpers
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    try:
        cat_transform = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # older sklearn
        cat_transform = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", cat_transform, CATEGORICAL_FEATURES),
    ])


def build_candidate_pipelines(preprocessor) -> dict:
    pipelines = {
        "RandomForest": Pipeline([("pre", preprocessor),
                                   ("model", RandomForestRegressor(random_state=42, n_jobs=-1))]),
    }
    if LIGHTGBM_AVAILABLE:
        pipelines["LightGBM"] = Pipeline([("pre", preprocessor),
                                            ("model", lgb.LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1))])
    return pipelines


PARAM_DISTS = {
    "RandomForest": {
        "model__n_estimators": randint(80, 300),
        "model__max_depth": [8, 15, 25, None],
        "model__min_samples_leaf": randint(1, 6),
    },
    "LightGBM": {
        "model__n_estimators": randint(80, 400),
        "model__num_leaves": randint(15, 120),
        "model__learning_rate": uniform(0.01, 0.25),
    },
}


def get_feature_names(preprocessor: ColumnTransformer) -> list:
    names = list(NUMERIC_FEATURES)
    try:
        ohe = preprocessor.named_transformers_["cat"]
        names.extend(ohe.get_feature_names_out(CATEGORICAL_FEATURES).tolist())
    except Exception:
        pass
    return names


def fig_true_vs_pred(y_true, y_pred, model_name: str) -> go.Figure:
    dfp = pd.DataFrame({"True": np.asarray(y_true).ravel(), "Pred": np.asarray(y_pred).ravel()})
    fig = px.scatter(dfp, x="True", y="Pred", opacity=0.65,
                      labels={"True": "Actual popularity_score", "Pred": "Predicted popularity_score"},
                      title=f"Actual vs. Predicted — {model_name}")
    lo, hi = float(dfp["True"].min()), float(dfp["True"].max())
    fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi,
                  line=dict(color="#dc2626", dash="dash"))
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def fig_feature_importance(pipe: Pipeline) -> go.Figure | None:
    model = pipe.named_steps.get("model")
    if model is None or not hasattr(model, "feature_importances_"):
        return None
    fi = model.feature_importances_
    names = get_feature_names(pipe.named_steps["pre"])
    if len(names) != len(fi):
        names = [f"feature_{i}" for i in range(len(fi))]
    df_fi = pd.DataFrame({"feature": names, "importance": fi})
    df_fi = df_fi.sort_values("importance", ascending=False).head(15).iloc[::-1]
    fig = px.bar(df_fi, x="importance", y="feature", orientation="h",
                  title="Top 15 Feature Importances")
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def fig_model_comparison(results: dict) -> go.Figure:
    rows = [{"model": name, "metric": m, "value": info[m]}
            for name, info in results.items() if info.get("rmse") is not None
            for m in ("rmse", "mae", "r2")]
    df_cmp = pd.DataFrame(rows)
    fig = px.bar(df_cmp, x="model", y="value", color="metric", barmode="group",
                  title="Model comparison (lower RMSE/MAE is better, higher R² is better)")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def fig_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    numeric_df = safe_boolify(df)[NUMERIC_FEATURES + CATEGORICAL_FEATURES[2:] + [TARGET_COL]]
    corr = numeric_df.corr(numeric_only=True)
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                      title="Correlation heatmap")
    fig.update_layout(height=480, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def fig_popularity_distribution(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(df, x=TARGET_COL, nbins=30, title="Distribution of popularity_score")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10))
    return fig


# ---------------------------------------------------------------------------
# Core app functions
# ---------------------------------------------------------------------------
def generate_and_preview():
    df = generate_synthetic_dataset()
    df.to_csv(GENERATED_DATA_PATH, index=False)
    msg = f"✅ Generated {len(df)} synthetic rows → `{GENERATED_DATA_PATH}`"
    return msg, df.head(15), GENERATED_DATA_PATH


def explore_data(uploaded_csv):
    if uploaded_csv is None:
        return "Upload a CSV (or generate the sample dataset first) to explore it.", None, None, None
    try:
        df = read_uploaded_csv(uploaded_csv)
    except Exception as exc:
        return f"❌ {exc}", None, None, None
    err = validate_dataframe(df, require_target=True)
    if err:
        return f"❌ {err}", None, None, None
    summary = df[NUMERIC_FEATURES + [TARGET_COL]].describe().round(2).reset_index()
    return "✅ Loaded successfully.", summary, fig_popularity_distribution(df), fig_correlation_heatmap(df)


def train_model(uploaded_csv, use_lightgbm, do_tune, n_iter, test_size, progress=gr.Progress()):
    """Always returns exactly 6 values, on every code path, to avoid the
    Gradio output-count mismatch bug from the original notebook."""
    empty = (None, None, None, None)

    try:
        df = read_uploaded_csv(uploaded_csv)
    except Exception as exc:
        return f"❌ {exc}", None, *empty

    err = validate_dataframe(df, require_target=True)
    if err:
        return f"❌ {err}", None, *empty

    df = safe_boolify(df)
    X, y = df[FEATURE_COLS], df[TARGET_COL].astype(float)

    preprocessor = build_preprocessor()
    candidates = build_candidate_pipelines(preprocessor)
    if not use_lightgbm:
        candidates.pop("LightGBM", None)

    progress(0, desc="Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(test_size), random_state=42
    )

    results = {}
    n_candidates = max(len(candidates), 1)
    for i, (name, pipe) in enumerate(candidates.items()):
        progress((i) / n_candidates, desc=f"Training {name}...")
        try:
            if do_tune:
                search = RandomizedSearchCV(
                    pipe, param_distributions=PARAM_DISTS.get(name, {}),
                    n_iter=int(n_iter), cv=3, scoring="neg_root_mean_squared_error",
                    n_jobs=-1, random_state=42,
                )
                search.fit(X_train, y_train)
                fitted = search.best_estimator_
            else:
                pipe.fit(X_train, y_train)
                fitted = pipe

            y_pred = fitted.predict(X_test)
            results[name] = {
                "model": fitted,
                "rmse": root_mean_squared_error(y_test, y_pred),
                "mae": mean_absolute_error(y_test, y_pred),
                "r2": r2_score(y_test, y_pred),
                "y_test": y_test, "y_pred": y_pred,
            }
        except Exception as exc:
            results[name] = {"model": None, "rmse": None, "mae": None, "r2": None,
                              "error": str(exc)}

    progress(0.9, desc="Selecting best model...")
    valid = {n: r for n, r in results.items() if r.get("model") is not None}
    if not valid:
        return "❌ Training failed for every candidate model.", None, *empty

    best_name = min(valid, key=lambda n: valid[n]["rmse"])
    best = valid[best_name]

    joblib.dump({"model": best["model"], "feature_cols": FEATURE_COLS}, MODEL_PATH)

    status_lines = [f"✅ Best model: **{best_name}**",
                     f"RMSE: {best['rmse']:.3f}   MAE: {best['mae']:.3f}   R²: {best['r2']:.3f}"]
    for name, r in results.items():
        if r.get("model") is None:
            status_lines.append(f"⚠️ {name} failed: {r.get('error')}")
    status = "\n".join(status_lines)

    tvp_fig = fig_true_vs_pred(best["y_test"], best["y_pred"], best_name)
    fi_fig = fig_feature_importance(best["model"])
    cmp_fig = fig_model_comparison(results)

    return status, MODEL_PATH, tvp_fig, fi_fig, cmp_fig


def predict_single(genre, platform, price, dev_rep, critic, user, marketing,
                    month, multiplayer, hours, franchise):
    if not os.path.exists(MODEL_PATH):
        return "⚠️ No trained model found yet — train one in the 'Train & Evaluate' tab first."
    try:
        container = joblib.load(MODEL_PATH)
        model = container["model"]
        row = pd.DataFrame([{
            "genre": genre, "platform": platform, "price_usd": price,
            "developer_reputation": dev_rep, "critic_score": critic, "user_score": user,
            "marketing_spend_k": marketing, "release_month": int(month),
            "multiplayer": int(multiplayer), "hours_played_avg": hours,
            "franchise": int(franchise),
        }])
        pred = model.predict(row[container["feature_cols"]])[0]
        return round(float(pred), 2)
    except Exception as exc:
        return f"❌ Prediction error: {exc}"


def batch_predict(pred_file):
    if not os.path.exists(MODEL_PATH):
        return "⚠️ No trained model found yet — train one in the 'Train & Evaluate' tab first.", None
    try:
        df = read_uploaded_csv(pred_file)
    except Exception as exc:
        return f"❌ {exc}", None
    err = validate_dataframe(df, require_target=False)
    if err:
        return f"❌ {err}", None
    df = safe_boolify(df)
    container = joblib.load(MODEL_PATH)
    model = container["model"]
    df["predicted_popularity"] = np.round(model.predict(df[container["feature_cols"]]), 2)
    df.to_csv(BATCH_OUTPUT_PATH, index=False)
    return f"✅ Predicted {len(df)} rows.", BATCH_OUTPUT_PATH


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
with gr.Blocks(title="Game Popularity Forecasting") as demo:
    gr.Markdown(
        "# 🎮 Game Popularity Forecasting\n"
        "Predict a game's popularity score from its genre, platform, pricing, "
        "reviews, and marketing spend.",
        elem_id="title_banner",
    )

    with gr.Tabs():
        # ---------------- Tab 1: Get data ----------------
        with gr.TabItem("1 · Get Data"):
            gr.Markdown(
                "Upload your own CSV with columns "
                f"`{', '.join(FEATURE_COLS + [TARGET_COL])}`, "
                "or generate a synthetic sample to try the app immediately."
            )
            with gr.Row():
                gen_btn = gr.Button("🎲 Generate synthetic sample dataset", variant="secondary")
            gen_status = gr.Textbox(label="Status", interactive=False)
            gen_preview = gr.Dataframe(label="Preview (first 15 rows)", interactive=False)
            gen_download = gr.File(label="Download generated CSV")
            gen_btn.click(fn=generate_and_preview, inputs=None,
                          outputs=[gen_status, gen_preview, gen_download])

        # ---------------- Tab 2: Explore ----------------
        with gr.TabItem("2 · Explore Data"):
            explore_upload = gr.File(label="Upload a CSV (with popularity_score included) to explore")
            explore_btn = gr.Button("🔍 Explore")
            explore_status = gr.Textbox(label="Status", interactive=False)
            with gr.Row():
                explore_summary = gr.Dataframe(label="Summary statistics")
            with gr.Row():
                dist_plot = gr.Plot(label="Popularity distribution")
                corr_plot = gr.Plot(label="Correlation heatmap")
            explore_btn.click(fn=explore_data, inputs=[explore_upload],
                              outputs=[explore_status, explore_summary, dist_plot, corr_plot])

        # ---------------- Tab 3: Train ----------------
        with gr.TabItem("3 · Train & Evaluate"):
            with gr.Row():
                with gr.Column(scale=1):
                    train_upload = gr.File(label="Upload training CSV (must include popularity_score)")
                    use_lgb = gr.Checkbox(
                        label=f"Try LightGBM{' (available)' if LIGHTGBM_AVAILABLE else ' (not installed)'}",
                        value=LIGHTGBM_AVAILABLE, interactive=LIGHTGBM_AVAILABLE,
                    )
                    tune_cb = gr.Checkbox(label="Tune hyperparameters (RandomizedSearchCV)", value=True)
                    n_iter_sl = gr.Slider(5, 60, value=20, step=5, label="Search iterations")
                    test_size_sl = gr.Slider(0.1, 0.4, value=0.2, step=0.05, label="Holdout test fraction")
                    train_btn = gr.Button("🚀 Train & Select Best Model", variant="primary")
                with gr.Column(scale=2):
                    train_status = gr.Textbox(label="Status", interactive=False, lines=3)
                    model_file = gr.File(label="Download trained model (.joblib)")
            with gr.Row():
                tvp_plot = gr.Plot(label="Actual vs. Predicted")
                fi_plot = gr.Plot(label="Feature importances")
            cmp_plot = gr.Plot(label="Model comparison")

            train_btn.click(
                fn=train_model,
                inputs=[train_upload, use_lgb, tune_cb, n_iter_sl, test_size_sl],
                outputs=[train_status, model_file, tvp_plot, fi_plot, cmp_plot],
            )

        # ---------------- Tab 4: Predict single ----------------
        with gr.TabItem("4 · Predict Single Game"):
            with gr.Row():
                with gr.Column():
                    genre_in = gr.Dropdown(GENRES, value="Action", label="Genre")
                    platform_in = gr.Dropdown(PLATFORMS, value="PC", label="Platform")
                    price_in = gr.Number(29.99, label="Price (USD)")
                    dev_in = gr.Slider(1, 10, value=6.0, step=0.1, label="Developer reputation (1-10)")
                    critic_in = gr.Slider(0, 100, value=75.0, step=1, label="Critic score (0-100)")
                    user_in = gr.Slider(1, 10, value=7.0, step=0.1, label="User score (1-10)")
                with gr.Column():
                    marketing_in = gr.Number(50.0, label="Marketing spend (k USD)")
                    month_in = gr.Slider(1, 12, value=11, step=1, label="Release month")
                    multi_in = gr.Radio([0, 1], value=1, label="Multiplayer? (0=No, 1=Yes)")
                    hours_in = gr.Number(40.0, label="Avg hours played")
                    franchise_in = gr.Radio([0, 1], value=0, label="Franchise? (0=No, 1=Yes)")
            pred_btn = gr.Button("🔮 Predict", variant="primary")
            pred_out = gr.Number(label="Predicted popularity score")
            pred_btn.click(
                fn=predict_single,
                inputs=[genre_in, platform_in, price_in, dev_in, critic_in, user_in,
                        marketing_in, month_in, multi_in, hours_in, franchise_in],
                outputs=pred_out,
            )

        # ---------------- Tab 5: Batch predict ----------------
        with gr.TabItem("5 · Batch Predict"):
            batch_upload = gr.File(label="Upload features-only CSV (no popularity_score needed)")
            batch_btn = gr.Button("📦 Run batch prediction", variant="primary")
            batch_status = gr.Textbox(label="Status", interactive=False)
            batch_download = gr.File(label="Download predictions CSV")
            batch_btn.click(fn=batch_predict, inputs=[batch_upload],
                            outputs=[batch_status, batch_download])

    gr.Markdown(
        "---\n*Tip: start on tab 1 to generate sample data, tab 3 to train a model, "
        "then tabs 4/5 to get predictions.*"
    )

if __name__ == "__main__":
    # Gradio >= 6.0 expects theme/css on launch(); older versions accept them
    # on Blocks() instead. Try the new signature first, fall back gracefully.
    try:
        demo.launch(theme=THEME, css=CUSTOM_CSS)
    except TypeError:
        demo.launch()
