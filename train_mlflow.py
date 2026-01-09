import os
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score
from sklearn.preprocessing import MinMaxScaler

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

import mlflow
import mlflow.statsmodels
import mlflow.tensorflow

warnings.filterwarnings("ignore")
sns.set(style="whitegrid")


# Config
ART_DIR = "artifacts"
LOG_DIR = os.path.join(ART_DIR, "logs")
PLOT_DIR = os.path.join(ART_DIR, "plots")
MODEL_DIR = os.path.join(ART_DIR, "models")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

LOG_PATH = os.path.join(LOG_DIR, "training_log.txt")
log_file = open(LOG_PATH, "w", encoding="utf-8")


def log_print(message: str):
    print(message)
    log_file.write(message + "\n")
    log_file.flush()


start_time = datetime.now()


# MLflow setup
mlflow.set_experiment("russia_real_estate_ts")

run_name = f"ts_run_{start_time.strftime('%Y%m%d_%H%M%S')}"


# Helpers
def _safe_log1p(y):
    return np.log1p(np.asarray(y, dtype=float))


def _safe_expm1(y):
    return np.expm1(np.asarray(y, dtype=float))


def _clip_nonnegative(x):
    return np.maximum(np.asarray(x, dtype=float), 0.0)


def smape(y_true, y_pred, eps=1e-9):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred) + eps)
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom))


def _fit_model(model_name, model_obj, y_series, dates_series):
    if model_name == "Prophet":
        model_obj.fit(y_series, dates_series)
    else:
        model_obj.fit(y_series)


def _predict_model(model_name, model_obj, y_series, steps):
    if model_name == "LSTM":
        lb = int(getattr(model_obj, "lookback", 7))
        return model_obj.predict(y_series[-lb:], steps)
    elif model_name == "Prophet":
        return model_obj.predict(steps, freq="MS")
    else:
        return model_obj.predict(steps)


def _eval_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred))
    s = smape(y_true, y_pred)

    try:
        r2 = float(r2_score(y_true, y_pred))
    except Exception:
        r2 = float("nan")

    return {"RMSE": rmse, "MAE": mae, "MAPE": mape, "SMAPE": s, "R2": r2}


# Models
class ARIMAModel:
    def __init__(self, p_range=(0, 3), d_range=(0, 1), q_range=(0, 3), trend="n", use_log=True):
        self.model = None
        self.order_ = None
        self.aic_ = None
        self.history = []
        self.p_range = p_range
        self.d_range = d_range
        self.q_range = q_range
        self.trend = trend
        self.use_log = use_log

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        y_fit = _safe_log1p(y) if self.use_log else y

        best = None
        best_aic = np.inf
        best_order = None

        for p in range(self.p_range[0], self.p_range[1] + 1):
            for d in range(self.d_range[0], self.d_range[1] + 1):
                for q in range(self.q_range[0], self.q_range[1] + 1):
                    if p == 0 and d == 0 and q == 0:
                        continue
                    try:
                        res = ARIMA(
                            y_fit,
                            order=(p, d, q),
                            trend=self.trend,
                            enforce_stationarity=False,
                            enforce_invertibility=False,
                        ).fit(method_kwargs={"maxiter": 500})
                        if res.aic < best_aic:
                            best_aic = res.aic
                            best = res
                            best_order = (p, d, q)
                    except Exception:
                        continue

        if best is None:
            best_order = (1, 1, 1)
            best = ARIMA(
                y_fit,
                order=best_order,
                trend=self.trend,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit()
            self.history.append("fallback_fixed_111")
            best_aic = float(getattr(best, "aic", np.nan))
        else:
            self.history.append("grid_aic")

        self.model = best
        self.order_ = best_order
        self.aic_ = float(best_aic) if np.isfinite(best_aic) else None

    def predict(self, steps):
        forecast = self.model.get_forecast(steps=steps).predicted_mean
        pred = np.asarray(forecast, dtype=float)
        pred = _safe_expm1(pred) if self.use_log else pred
        return _clip_nonnegative(pred)


class SARIMAModel:
    def __init__(
        self,
        season_length=12,
        p_range=(0, 2), d_range=(0, 1), q_range=(0, 2),
        P_range=(0, 1), D_range=(0, 1), Q_range=(0, 1),
        trend="n",
        use_log=True
    ):
        self.model = None
        self.order_ = None
        self.seasonal_order_ = None
        self.aic_ = None
        self.history = []

        self.season_length = season_length
        self.p_range, self.d_range, self.q_range = p_range, d_range, q_range
        self.P_range, self.D_range, self.Q_range = P_range, D_range, Q_range
        self.trend = trend
        self.use_log = use_log

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        y_fit = _safe_log1p(y) if self.use_log else y

        best = None
        best_aic = np.inf
        best_order = None
        best_sorder = None

        for p in range(self.p_range[0], self.p_range[1] + 1):
            for d in range(self.d_range[0], self.d_range[1] + 1):
                for q in range(self.q_range[0], self.q_range[1] + 1):
                    for P in range(self.P_range[0], self.P_range[1] + 1):
                        for D in range(self.D_range[0], self.D_range[1] + 1):
                            for Q in range(self.Q_range[0], self.Q_range[1] + 1):
                                if (p, d, q) == (0, 0, 0) and (P, D, Q) == (0, 0, 0):
                                    continue
                                try:
                                    res = SARIMAX(
                                        y_fit,
                                        order=(p, d, q),
                                        seasonal_order=(P, D, Q, self.season_length),
                                        trend=self.trend,
                                        enforce_stationarity=False,
                                        enforce_invertibility=False,
                                    ).fit(disp=False, method_kwargs={"maxiter": 500})
                                    if res.aic < best_aic:
                                        best_aic = res.aic
                                        best = res
                                        best_order = (p, d, q)
                                        best_sorder = (P, D, Q, self.season_length)
                                except Exception:
                                    continue

        if best is None:
            best = ARIMA(
                y_fit, order=(1, 1, 1),
                trend=self.trend,
                enforce_stationarity=False,
                enforce_invertibility=False
            ).fit()
            self.order_ = (1, 1, 1)
            self.seasonal_order_ = None
            self.history.append("fallback_arima")
            best_aic = float(getattr(best, "aic", np.nan))
        else:
            self.history.append("grid_aic")
            self.order_ = best_order
            self.seasonal_order_ = best_sorder

        self.model = best
        self.aic_ = float(best_aic) if np.isfinite(best_aic) else None

    def predict(self, steps):
        forecast = self.model.get_forecast(steps=steps).predicted_mean
        pred = np.asarray(forecast, dtype=float)
        pred = _safe_expm1(pred) if self.use_log else pred
        return _clip_nonnegative(pred)


class ProphetModel:
    def __init__(
        self,
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        interval_width=0.95,
        changepoint_prior_scale=0.05,
    ):
        self.model = None
        self.history = []
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.interval_width = interval_width
        self.changepoint_prior_scale = changepoint_prior_scale

    def fit(self, y, dates):
        y = np.asarray(y, dtype=float)
        dates = pd.to_datetime(np.asarray(dates))
        df_prophet = pd.DataFrame({"ds": dates, "y": y})

        self.model = Prophet(
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            interval_width=self.interval_width,
            changepoint_prior_scale=self.changepoint_prior_scale,
        )

        import sys
        with open(os.devnull, "w") as devnull:
            old = sys.stdout
            sys.stdout = devnull
            self.model.fit(df_prophet)
            sys.stdout = old

        self.history.append("успешно")

    def predict(self, steps, freq="MS"):
        future = self.model.make_future_dataframe(periods=steps, freq=freq)
        forecast = self.model.predict(future)
        pred = forecast["yhat"].values[-steps:]
        return _clip_nonnegative(pred)


class LSTMModel:
    def __init__(self, lookback=4, epochs=200, batch_size=16, dropout=0.2, patience=15):
        self.model = None
        self.scaler = MinMaxScaler()
        self.lookback = int(lookback)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.dropout = float(dropout)
        self.patience = int(patience)
        self.history = []

    def _make_xy(self, y_scaled):
        X, Y = [], []
        for i in range(len(y_scaled) - self.lookback):
            X.append(y_scaled[i : i + self.lookback])
            Y.append(y_scaled[i + self.lookback])
        return np.array(X), np.array(Y)

    def fit(self, y):
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        y_scaled = self.scaler.fit_transform(y)

        X, Y = self._make_xy(y_scaled)
        if len(X) < 10:
            raise ValueError("Слишком мало данных для LSTM при данном lookback")

        self.model = Sequential(
            [
                LSTM(64, input_shape=(self.lookback, 1), return_sequences=True),
                Dropout(self.dropout),
                LSTM(32),
                Dropout(self.dropout),
                Dense(16, activation="relu"),
                Dense(1),
            ]
        )
        self.model.compile(optimizer="adam", loss="mse")

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=self.patience, restore_best_weights=True),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=max(3, self.patience // 3),
                min_lr=1e-6,
            ),
        ]

        self.model.fit(
            X,
            Y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=0,
            shuffle=False,
        )
        self.history.append("успешно")

    def predict(self, y_last, steps):
        y_last = np.asarray(y_last, dtype=float).reshape(-1, 1)
        y_scaled = self.scaler.transform(y_last)

        if len(y_scaled) < self.lookback:
            raise ValueError(f"Нужно минимум {self.lookback} последних точек для predict()")

        preds = []
        current = y_scaled[-self.lookback :].copy()

        for _ in range(int(steps)):
            pred = self.model.predict(current.reshape(1, self.lookback, 1), verbose=0)
            preds.append(pred[0, 0])
            current = np.vstack([current[1:], pred])

        preds = np.array(preds).reshape(-1, 1)
        preds_inv = self.scaler.inverse_transform(preds).flatten()
        return _clip_nonnegative(preds_inv)


# Main
with mlflow.start_run(run_name=run_name):
    # ---------- Step 1 ----------
    log_print("1.")
    log_print("-" * 80)

    df = pd.read_csv("preprocessed_data.csv")
    df_sorted = df.sort_values(by=["year", "month", "day_of_week"]).reset_index(drop=True)
    df_sorted["date"] = pd.to_datetime(df_sorted[["year", "month"]].assign(day=1))
    daily_prices = df_sorted.groupby("date")["price"].mean().reset_index()
    daily_prices.columns = ["date", "price"]
    daily_prices = daily_prices.sort_values("date").reset_index(drop=True)

    y_full = daily_prices["price"].values
    dates_full = daily_prices["date"].values

    total_samples = len(y_full)
    train_size = int(0.5 * total_samples)
    test_size = int(0.05 * total_samples)

    y_train = y_full[:train_size]
    dates_train = dates_full[:train_size]

    test_arrays = []
    test_dates = []
    for i in range(10):
        start_idx = train_size + i * test_size
        end_idx = start_idx + test_size
        test_arrays.append(y_full[start_idx:end_idx])
        test_dates.append(dates_full[start_idx:end_idx])

    log_print(f"Всего: {total_samples}")
    log_print(f"Размер train: {len(y_train)} ({len(y_train) / total_samples * 100:.1f}%)")
    log_print(f"Размер каждого test: {test_size} ({test_size / total_samples * 100:.1f}%)")
    log_print("Количество test: 10")

    mlflow.log_params({
        "dataset": "russia-real-estate-20182021 (preprocessed)",
        "target": "price",
        "total_samples": int(total_samples),
        "train_size": int(train_size),
        "test_size": int(test_size),
        "n_tests": 10
    })

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    axes[0].plot(dates_train, y_train, label="Train", color="blue", linewidth=2, alpha=0.7)
    colors = plt.cm.Oranges(np.linspace(0.4, 1, 10))
    for i, test_arr in enumerate(test_arrays):
        axes[0].plot(test_dates[i], test_arr, label=f"Test_{i+1}", color=colors[i], linewidth=1.5)

    axes[0].set_title("Разбиение временного ряда", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Дата")
    axes[0].set_ylabel("Цена")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].axis("off")
    plt.tight_layout()

    split_plot_path = os.path.join(PLOT_DIR, "01_data_split.png")
    plt.savefig(split_plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    log_print(f"График разбиения данных: {split_plot_path}\n")

    mlflow.log_artifact(split_plot_path)

    # ---------- Step 2 ----------
    log_print("2.")
    log_print("-" * 80)

    log_print("Модели грузим")
    arima_model = ARIMAModel()
    sarima_model = SARIMAModel()
    prophet_model = ProphetModel()
    lstm_model = LSTMModel()

    models = {
        "ARIMA": arima_model,
        "SARIMA": sarima_model,
        "Prophet": prophet_model,
        "LSTM": lstm_model,
    }

    mlflow.log_params({
        "arima_p_range": str(arima_model.p_range),
        "arima_d_range": str(arima_model.d_range),
        "arima_q_range": str(arima_model.q_range),
        "sarima_season_length": int(sarima_model.season_length),
        "lstm_lookback": int(lstm_model.lookback),
        "lstm_epochs": int(lstm_model.epochs),
        "lstm_batch_size": int(lstm_model.batch_size),
        "lstm_dropout": float(lstm_model.dropout),
        "lstm_patience": int(lstm_model.patience),
        "prophet_changepoint_prior_scale": float(prophet_model.changepoint_prior_scale),
        "prophet_interval_width": float(prophet_model.interval_width),
    })

    log_print("Обучение ARIMA")
    arima_model.fit(y_train)
    log_print("ARIMA обучена")

    log_print("Обучение SARIMA")
    sarima_model.fit(y_train)
    log_print("SARIMA обучена")

    log_print("Обучение Prophet")
    prophet_model.fit(y_train, dates_train)
    log_print("Prophet обучена")

    log_print("Обучение LSTM")
    lstm_model.fit(y_train)
    log_print("LSTM обучена\n")

    # ---------- Step 3 ----------
    log_print("3.")
    log_print("-" * 80)

    test_1 = test_arrays[0]
    best_model = None
    best_rmse = float("inf")
    history_models = {name: [] for name in models.keys()}

    baseline_metrics = {}

    for name, model in models.items():
        try:
            pred = _predict_model(name, model, y_train, len(test_1))
            m = _eval_metrics(test_1, pred)
            baseline_metrics[name] = m
            history_models[name].append(m)

            log_print(f"{name}: RMSE={m['RMSE']:.2f} | MAE={m['MAE']:.2f} | MAPE={m['MAPE']:.4f} | SMAPE={m['SMAPE']:.4f} | R2={m['R2']:.4f}")

            if m["RMSE"] < best_rmse:
                best_rmse = m["RMSE"]
                best_model = name
        except Exception as e:
            log_print(f"✗ {name} ошибка: {e}")

    log_print(f"\nБазовая модель: {best_model} (RMSE={best_rmse:.2f})\n")

    for model_name, m in baseline_metrics.items():
        mlflow.log_metrics({f"{model_name}_RMSE": m["RMSE"], f"{model_name}_MAE": m["MAE"], f"{model_name}_MAPE": m["MAPE"],
                            f"{model_name}_SMAPE": m["SMAPE"], f"{model_name}_R2": m["R2"]}, step=1)

    mlflow.log_param("baseline_model", best_model)
    mlflow.log_metric("baseline_best_rmse", float(best_rmse))

    # ---------- Step 4 ----------
    log_print("4.")
    log_print("-" * 80)

    base_model = best_model
    base_rmse = best_rmse

    y_train_expanded = y_train.copy()
    dates_train_expanded = dates_train.copy()

    rmse_threshold = best_rmse * 1.3
    mlflow.log_params({"rmse_threshold_multiplier": 1.3, "rmse_threshold": float(rmse_threshold)})

    algorithm_log = []
    retraining_events = []

    best_model_metrics_by_iter = []   # list of dicts per iteration
    best_model_preds_concat = []
    best_model_true_concat = []

    colors_pred = {"ARIMA": "blue", "SARIMA": "green", "Prophet": "red", "LSTM": "purple"}

    for test_idx in range(0, 10):
        log_print(f"{'='*80}")
        log_print(f"ИТЕРАЦИЯ {test_idx+1}: TEST_{test_idx+1}")
        log_print(f"{'='*80}")

        test_data = test_arrays[test_idx]
        test_date = test_dates[test_idx]

        current_metrics = {}
        current_preds = {}

        for name, model in models.items():
            try:
                pred = _predict_model(name, model, y_train_expanded, len(test_data))
                current_preds[name] = pred
                m = _eval_metrics(test_data, pred)
                current_metrics[name] = m
                history_models[name].append(m)

                mark = "BASE" if name == base_model else "   "
                log_print(f"{mark} {name}: RMSE={m['RMSE']:.2f} | MAE={m['MAE']:.2f} | MAPE={m['MAPE']:.4f} | SMAPE={m['SMAPE']:.4f} | R2={m['R2']:.4f}")
            except Exception as e:
                log_print(f"{name} ошибка: {e}")

        # best on this iteration by RMSE
        best_model_current = base_model
        best_rmse_current = float("inf")
        for name, m in current_metrics.items():
            if m["RMSE"] < best_rmse_current:
                best_rmse_current = m["RMSE"]
                best_model_current = name

        step = int(test_idx + 1)

        for model_name, m in current_metrics.items():
            mlflow.log_metrics({
                f"{model_name}_RMSE": m["RMSE"],
                f"{model_name}_MAE": m["MAE"],
                f"{model_name}_MAPE": m["MAPE"],
                f"{model_name}_SMAPE": m["SMAPE"],
                f"{model_name}_R2": m["R2"],
            }, step=step)

        best_m = current_metrics.get(best_model_current, None)
        if best_m is not None:
            mlflow.log_metrics({
                "BEST_window_RMSE": best_m["RMSE"],
                "BEST_window_MAE": best_m["MAE"],
                "BEST_window_MAPE": best_m["MAPE"],
                "BEST_window_SMAPE": best_m["SMAPE"],
                "BEST_window_R2": best_m["R2"],
            }, step=step)
            mlflow.set_tag(f"iter_{step}_best_model", best_model_current)

            best_model_metrics_by_iter.append({"iteration": step, "best_model": best_model_current, **best_m})
            best_model_preds_concat.append(current_preds[best_model_current])
            best_model_true_concat.append(test_data)

        # switch base model?
        if best_model_current != base_model:
            log_print(f"\n  ПЕРЕКЛЮЧЕНИЕ: {base_model} -> {best_model_current}")
            algorithm_log.append({
                "iteration": int(test_idx + 1),
                "action": "model_switch",
                "from": str(base_model),
                "to": str(best_model_current),
                "new_rmse": float(best_rmse_current),
            })
            base_model = best_model_current
            base_rmse = best_rmse_current
            mlflow.log_metric("model_switch", 1.0, step=step)
        else:
            mlflow.log_metric("model_switch", 0.0, step=step)

        mlflow.log_metric("iter_best_rmse", float(best_rmse_current), step=step)
        mlflow.log_metric("train_size_expanded", float(len(y_train_expanded)), step=step)

        # trigger retrain?
        if best_rmse_current > rmse_threshold:
            log_print("\n  ПАДЕНИЕ ТОЧНОСТИ ОБНАРУЖЕНО -> ПЕРЕОБУЧЕНИЕ")
            mlflow.log_metric("retrain_event", 1.0, step=step)

            y_train_expanded = np.concatenate([y_train_expanded, test_data])
            dates_train_expanded = np.concatenate([dates_train_expanded, test_date])

            for name, model in models.items():
                try:
                    _fit_model(name, model, y_train_expanded, dates_train_expanded)
                except Exception as e:
                    log_print(f"     {name} ошибка переобучения: {e}")

            retraining_events.append({
                "iteration": int(test_idx + 1),
                "trigger_rmse": float(best_rmse_current),
                "threshold": float(rmse_threshold),
                "train_size": int(len(y_train_expanded)),
            })
        else:
            mlflow.log_metric("retrain_event", 0.0, step=step)
            y_train_expanded = np.concatenate([y_train_expanded, test_data])
            dates_train_expanded = np.concatenate([dates_train_expanded, test_date])

        # plot predictions for this test
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(test_date, test_data, "o-", label="Реальные данные", linewidth=2.5, markersize=5, color="black")

        for name, pred in current_preds.items():
            try:
                rmse_val = current_metrics[name]["RMSE"]
                ax.plot(test_date, pred, "--", label=f"{name} (RMSE={rmse_val:.2f})",
                        linewidth=2, color=colors_pred.get(name, "gray"), alpha=0.7)
            except Exception:
                pass

        ax.set_title(f"Предсказания всех моделей на TEST_{test_idx+1}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Дата")
        ax.set_ylabel("Цена")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        p = os.path.join(PLOT_DIR, f"test_{test_idx+1:02d}_predictions.png")
        plt.savefig(p, dpi=150, bbox_inches="tight")
        plt.close()
        mlflow.log_artifact(p)

    if best_model_preds_concat and best_model_true_concat:
        y_pred_all = np.concatenate(best_model_preds_concat)
        y_true_all = np.concatenate(best_model_true_concat)
        m_all = _eval_metrics(y_true_all, y_pred_all)

        mlflow.log_metrics({
            "BEST_overall_RMSE": m_all["RMSE"],
            "BEST_overall_MAE": m_all["MAE"],
            "BEST_overall_MAPE": m_all["MAPE"],
            "BEST_overall_SMAPE": m_all["SMAPE"],
            "BEST_overall_R2": m_all["R2"],
        })

    # ---------- Step 5 ----------
    log_print("5.")
    log_print("=" * 80)

    mlflow.log_param("final_model", base_model)
    mlflow.log_metric("final_rmse", float(base_rmse))

    # JSON artifacts
    algo_path = os.path.join(ART_DIR, "algorithm_log.json")
    with open(algo_path, "w", encoding="utf-8") as f:
        json.dump(algorithm_log, f, ensure_ascii=False, indent=2)
    mlflow.log_artifact(algo_path)

    retrain_path = os.path.join(ART_DIR, "retraining_events.json")
    with open(retrain_path, "w", encoding="utf-8") as f:
        json.dump(retraining_events, f, ensure_ascii=False, indent=2)
    mlflow.log_artifact(retrain_path)

    bestwin_path = os.path.join(ART_DIR, "best_model_metrics_by_iter.json")
    with open(bestwin_path, "w", encoding="utf-8") as f:
        json.dump(best_model_metrics_by_iter, f, ensure_ascii=False, indent=2)
    mlflow.log_artifact(bestwin_path)

    # summary plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    ax = axes[0, 0]
    for model_name, hist in history_models.items():
        rmses = [h["RMSE"] for h in hist]
        ax.plot(range(1, len(rmses) + 1), rmses, "o-", label=model_name, linewidth=2, markersize=5)
    ax.set_title("RMSE по моделям на всех оценках", fontsize=11, fontweight="bold")
    ax.set_xlabel("Оценка (итерация)")
    ax.set_ylabel("RMSE")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    for model_name, hist in history_models.items():
        maes = [h["MAE"] for h in hist]
        ax.plot(range(1, len(maes) + 1), maes, "s-", label=model_name, linewidth=2, markersize=5)
    ax.set_title("MAE по моделям на всех оценках", fontsize=11, fontweight="bold")
    ax.set_xlabel("Оценка (итерация)")
    ax.set_ylabel("MAE")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    for model_name, hist in history_models.items():
        mapes = [h["MAPE"] for h in hist]
        ax.plot(range(1, len(mapes) + 1), mapes, "^-", label=model_name, linewidth=2, markersize=5)
    ax.set_title("MAPE по моделям на всех оценках", fontsize=11, fontweight="bold")
    ax.set_xlabel("Оценка (итерация)")
    ax.set_ylabel("MAPE")
    ax.legend()
    ax.grid(True, alpha=0.3)

    axes[1, 1].axis("off")
    axes[1, 1].text(0.05, 0.95, f"Final model: {base_model}\nFinal RMSE: {base_rmse:.2f}\nRetrains: {len(retraining_events)}",
                    fontsize=12, family="monospace", transform=axes[1, 1].transAxes, va="top")

    plt.tight_layout()
    metrics_plot_path = os.path.join(PLOT_DIR, "03_metrics_comparison.png")
    plt.savefig(metrics_plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    mlflow.log_artifact(metrics_plot_path)

    # save/log best model to MLflow
    best_model_name = base_model
    model_obj = models[best_model_name]

    meta = {
        "best_model": best_model_name,
        "final_rmse": float(base_rmse),
        "rmse_threshold": float(rmse_threshold),
        "train_size_final": int(len(y_train_expanded)),
        "lookback_lstm": int(getattr(model_obj, "lookback", 0)),
        "timestamp": datetime.now().isoformat(),
        "mlflow_run_id": mlflow.active_run().info.run_id,
    }

    try:
        if best_model_name in ["ARIMA", "SARIMA"]:
            mlflow.statsmodels.log_model(model_obj.model, artifact_path="model")
            meta["mlflow_logged_as"] = "mlflow.statsmodels"
            meta["artifact_path"] = "model"
        elif best_model_name == "LSTM":
            mlflow.tensorflow.log_model(model_obj.model, artifact_path="model")
            meta["mlflow_logged_as"] = "mlflow.tensorflow"
            meta["artifact_path"] = "model"

            import pickle
            scaler_path = os.path.join(MODEL_DIR, "lstm_scaler.pkl")
            with open(scaler_path, "wb") as f:
                pickle.dump(model_obj.scaler, f)
            mlflow.log_artifact(scaler_path)

        elif best_model_name == "Prophet":
            import pickle
            model_path = os.path.join(MODEL_DIR, "prophet_best.pkl")
            with open(model_path, "wb") as f:
                pickle.dump(model_obj.model, f)
            mlflow.log_artifact(model_path)
            meta["mlflow_logged_as"] = "artifact_pickle"
            meta["saved_as"] = model_path
        else:
            raise ValueError(f"Неизвестный тип модели: {best_model_name}")

        meta_path = os.path.join(MODEL_DIR, "best_model_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        mlflow.log_artifact(meta_path)

    except Exception as e:
        log_print(f"Ошибка при сохранении модели: {e}")

    # close + log text log
    log_print(f"Завершение: {datetime.now()}")
    log_print(f"Время выполнения: {datetime.now() - start_time}")
    log_file.close()
    mlflow.log_artifact(LOG_PATH)