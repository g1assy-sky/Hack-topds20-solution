import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from catboost import CatBoostRegressor

import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sns

LAGS = [1, 7, 14, 28, 56, 365]

WEATHER_PATTERNS = {
    "weather_clear": r"clear|cloudless|blue skies",
    "weather_cloudy": r"cloud|overcast",
    "weather_rain": r"rain|drizz|shower|downpour",
    "weather_snow": r"snow|flakes|flurr|sleet|blizzard",
    "weather_fog": r"fog|mist|haze|hazy",
    "weather_storm": r"thunder|lightning|storm",
    "weather_heavy": r"heavy|intense|strong|extreme|dense|severe",
    "weather_light": r"light|gentle|slight|mild|thin"
}

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")


def calendar(index):
    index = pd.DatetimeIndex(index)
    data = pd.DataFrame(index=index)

    data["year"] = index.year
    data["month"] = index.month
    data["day_of_week"] = index.dayofweek
    data["hour"] = index.hour
    data["phase"] = (
        data["day_of_week"] * 24 + data["hour"]
    )
    data["weekend"] = (data["day_of_week"] >= 5).astype(int)
    data["time_year"] = (
        (index - pd.Timestamp("2013-01-01")).total_seconds()
        / (86400 * 365.25)
    )
    angle = 2 * np.pi * index.dayofyear / 365.25

    data["sin_year"] = np.sin(angle)
    data["cos_year"] = np.cos(angle)
    data["sin_year2"] = np.sin(2 * angle)
    data["cos_year2"] = np.cos(2 * angle)
    dates = index.strftime("%m-%d")
    data["new_year"] = (dates == "01-01").astype(int)
    data["july4"] = (dates == "07-04").astype(int)
    data["christmas"] = (dates == "12-25").astype(int)

    return data


def prepare(raw):

    data = raw.copy()
    data["date_time"] = pd.to_datetime(data["date_time"])
    data["weather"] = data["weather"].fillna("unknown").astype(str)

    aggregation = {
        "temp": ("temp", "mean"),
        "rain": ("rain", "max"),
        "snow": ("snow", "max"),
        "clouds": ("clouds", "mean"),
        "weather": (
            "weather",
            lambda x: " | ".join(sorted(set(x)))
        ),
        "weather_count": ("weather", "nunique"),
        "observations": ("weather", "size")
    }

    if "taxi" in data.columns:
        aggregation["taxi"] = ("taxi", "mean")

    data = (
        data.groupby("date_time")
        .agg(**aggregation)
        .sort_index()
    )

    for name, pattern in WEATHER_PATTERNS.items():
        data[name] = (
            data["weather"]
            .str.contains(pattern, case=False, regex=True)
            .astype(int)
        )

    data["cloud_band"] = pd.cut(
        data["clouds"],
        bins=[
            -np.inf, 0.5, 2, 6.5, 10,
            20, 40, 60, 80, 100, np.inf
        ],
        labels=False
    ).fillna(-1).astype(int).astype(str)

    return data.join(calendar(data.index))


train_data = prepare(train)
test_data = prepare(test)

"""
print("Train:", train_data.shape)
print("Test:", test_data.shape)
"""

PHASE_FEATURES = [
    "time_year",
    "sin_year",
    "cos_year",
    "sin_year2",
    "cos_year2",
    "weekend",
    "new_year",
    "july4",
    "christmas"
]


def phase_design(data):

    X = data[PHASE_FEATURES].copy()

    for col in ["time_year", "sin_year", "cos_year"]:
        X[f"{col}_weekend"] = X[col] * data["weekend"]

    return X


def fit_phase(data):

    y = np.log1p(data["taxi"])

    profile = (
        y.groupby(data["phase"])
        .median()
        .reindex(range(168))
        .fillna(y.median())
    )

    base = data["phase"].map(profile)

    model = Ridge(alpha=10)

    model.fit(
        phase_design(data),
        y - base
    )

    return profile, model


def predict_phase(phase_model, data):

    profile, model = phase_model

    base = data["phase"].map(profile).to_numpy()

    correction = model.predict(phase_design(data))

    return np.maximum(base + correction, 0)


import matplotlib.pyplot as plt

profile, phase_model = fit_phase(train_data)

plt.figure(figsize=(16, 5))

plt.plot(
    np.arange(168),
    np.expm1(profile),
    color="steelblue"
)

for hour in range(0, 168, 24):
    plt.axvline(hour, color="gray", alpha=0.3)

plt.xticks(
    np.arange(0, 168, 24) + 12,
    ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
)

plt.xlabel("Фаза недели")
plt.ylabel("Количество поездок")
plt.title("Восстановленный недельный профиль")
plt.grid(alpha=0.2)

plt.show()


WEATHER_FEATURES = [
    "temp",
    "rain",
    "snow",
    "clouds",
    "cloud_band",
    "weather",
    "weather_count",
    "observations",
    "hour",
    "weekend",
    "month"
] + list(WEATHER_PATTERNS.keys())


CAT_FEATURES = [
    "weather",
    "cloud_band"
]


def fit_weather(data, phase_model):

    phase_prediction = predict_phase(phase_model, data)

    residuals = (
        np.log1p(data["taxi"]) - phase_prediction
    )

    model = CatBoostRegressor(
        iterations=400,
        depth=6,
        learning_rate=0.05,
        loss_function="RMSE",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=4,
        cat_features=CAT_FEATURES
    )

    model.fit(
        data[WEATHER_FEATURES],
        residuals
    )

    return model


def predict_weather(model, data):

    return model.predict(data[WEATHER_FEATURES])



STACK_CALENDAR = [
    "year",
    "month",
    "day_of_week",
    "hour",
    "phase",
    "weekend",
    "time_year",
    "sin_year",
    "cos_year",
    "new_year",
    "july4",
    "christmas"
]


def forecast_block(history, future):
    phase_model = fit_phase(history)
    weather_model = fit_weather(history, phase_model)

    phase_pred = predict_phase(phase_model, future)
    weather_pred = predict_weather(weather_model, future)

    combined_pred = np.expm1(
        np.maximum(phase_pred + weather_pred, 0)
    )

    grid = pd.date_range(
        start=history.index.min(),
        end=future.index.max(),
        freq="h"
    )

    grid_calendar = calendar(grid)

    grid_phase = pd.Series(
        np.expm1(predict_phase(phase_model, grid_calendar)),
        index=grid
    )

    completed = grid_phase.copy()

    completed.loc[history.index] = history["taxi"]

    completed.loc[future.index] = combined_pred

    rolling = completed.rolling(168, min_periods=168).mean()

    phase_rolling = grid_phase.rolling(
        168, min_periods=168
    ).mean()

    features = future[STACK_CALENDAR].copy()

    features["phase_log"] = phase_pred
    features["weather_residual"] = weather_pred

    for lag in LAGS:

        lag_values = (
            rolling.shift(lag * 24)
            .reindex(future.index)
        )

        lag_phase = (
            phase_rolling.shift(lag * 24)
            .reindex(future.index)
        )

        features[f"lag_{lag}"] = np.log1p(lag_values)

        features[f"lag_delta_{lag}"] = (
            np.log1p(lag_values)
            - np.log1p(lag_phase)
        )

    return features



oof_blocks = []

for year in range(2014, 2018):

    history = train_data[train_data["year"] < year]
    future = train_data[train_data["year"] == year]

    if history.empty or future.empty:
        continue

    # print(f"Обучение базовых моделей для {year} года")

    features = forecast_block(history, future)

    features["target_log"] = np.log1p(future["taxi"])

    oof_blocks.append(features)


oof = pd.concat(oof_blocks).sort_index()

# print("OOF shape:", oof.shape)



def fit_stack(data):

    X = data.drop(columns=["target_log"])

    y = (
        data["target_log"]
        - data["phase_log"]
        - data["weather_residual"]
    )

    model = CatBoostRegressor(
        iterations=300,
        depth=4,
        learning_rate=0.03,
        l2_leaf_reg=10,
        loss_function="RMSE",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=4
    )

    model.fit(X, y)

    return model


def predict_stack(model, features):

    correction = model.predict(features)

    prediction = (
        features["phase_log"]
        + features["weather_residual"]
        + correction
    )

    return np.expm1(np.maximum(prediction, 0))


def rmsle(y_true, y_pred):

    return np.sqrt(
        np.mean(
            (
                np.log1p(y_true)
                - np.log1p(np.maximum(y_pred, 0))
            ) ** 2
        )
    )


stack_train = oof[oof["year"] < 2017]

stack_valid = oof[
    (oof["year"] == 2017)
    & (oof["month"] <= 8)
]

validation_model = fit_stack(stack_train)

X_valid = stack_valid.drop(columns=["target_log"])

predictions = {
    "Phase": np.expm1(X_valid["phase_log"]),

    "Phase + Weather": np.expm1(
        np.maximum(
            X_valid["phase_log"]
            + X_valid["weather_residual"],
            0
        )
    ),

    "Stack": predict_stack(validation_model, X_valid)
}

dates = pd.to_datetime(train["date_time"])

mask = (
    (dates.dt.year == 2017)
    & (dates.dt.month <= 8)
)

y_valid = train.loc[mask, "taxi"].to_numpy()

for name, pred in predictions.items():

    prediction_by_time = pd.Series(
        np.asarray(pred),
        index=X_valid.index
    )

    row_predictions = (
        dates[mask]
        .map(prediction_by_time)
        .to_numpy()
    )

    error = rmsle(y_valid, row_predictions)
    score = 100 * (1 - np.log1p(error))
"""
    print(
        f"{name:20s} "
        f"RMSLE: {error:.5f} | Score: {score:.3f}"
    )
"""

final_model = fit_stack(oof)

test_features = forecast_block(
    train_data,
    test_data
)

test_prediction = predict_stack(
    final_model,
    test_features
)

prediction_by_time = pd.Series(
    test_prediction,
    index=test_data.index
)

submission = pd.DataFrame({
    "taxi": (
        pd.to_datetime(test["date_time"])
        .map(prediction_by_time)
        .to_numpy()
    )
})

submission.to_csv(
    "submission_stack.csv",
    index=False
)

print("\nSubmission сохранён")
print(submission.head())