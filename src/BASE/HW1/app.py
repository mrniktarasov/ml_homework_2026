from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model.pickle"
SAMPLE_CSV_PATH = Path(__file__).parent / "sample_cars.csv"
TRAIN_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"

# Модель предсказывает цену в индийских рупиях (INR).
# Курсы ориентировочные (на конец ноября 2026).
INR_TO_USD = 0.0108
INR_TO_RUB = 0.88

PLOT_W = 5.2
PLOT_H = 3.4


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_eda_data():
    """Train: дубли, to_float, медианы."""
    df = pd.read_csv(TRAIN_URL).copy()
    cols = df.columns.drop("selling_price")
    df = df.drop_duplicates(subset=cols, keep="first", ignore_index=True)

    for col in ["mileage", "engine", "max_power"]:
        df[col] = df[col].apply(
            lambda x: np.nan
            if pd.isna(x) or len(str(x).split(" ")[0]) == 0
            else float(str(x).split(" ")[0])
        )

    if "torque" in df.columns:
        df = df.drop(columns=["torque"])

    fill_values = {
        "mileage": round(df["mileage"].median(), 1),
        "engine": round(df["engine"].median()),
        "max_power": round(df["max_power"].median(), 1),
        "seats": round(df["seats"].median()),
    }
    df = df.fillna(value=fill_values)
    df[["engine", "seats"]] = df[["engine", "seats"]].astype(int)

    return df


def get_model_coefs(model):
    ridge = model.named_steps["model"]
    pre = model.named_steps["pre"]
    names = list(pre.get_feature_names_out())

    return pd.Series(ridge.coef_, index=names).rename("coefficient")


def convert_price(inr: float) -> dict:
    return {
        "inr": inr,
        "usd": inr * INR_TO_USD,
        "rub": inr * INR_TO_RUB,
    }


def show_price_metrics(inr: float):
    prices = convert_price(inr)

    c1, c2, c3 = st.columns(3)

    c1.metric("INR (₹)", f"{prices['inr']:,.0f}")
    c2.metric("USD ($)", f"{prices['usd']:,.0f}")
    c3.metric("RUB (₽)", f"{prices['rub']:,.0f}")

    st.caption(f"Курс: 1 ₹ ≈ {INR_TO_USD} $ ≈ {INR_TO_RUB} ₽ (ориентировочно)")


def show_plot(fig, *, center: bool = False):
    fig.tight_layout()
    if center:
        _left, mid, _right = st.columns([1, 2, 1])
        with mid:
            st.pyplot(fig, use_container_width=True)
    else:
        st.pyplot(fig, use_container_width=True)
    plt.close(fig)


st.set_page_config(page_title="Прогноз цены авто", layout="wide")
st.title("Прогноз цены подержанного автомобиля")
st.caption("Инференс из `model.pickle` (StandardScaler + OneHotEncoder + Ridge)")

if not MODEL_PATH.exists():
    st.error("Нет файла `model.pickle` рядом с app.py.")
    st.stop()

model = load_model()
feature_cols = list(model.feature_names_in_)
df_eda = load_eda_data()

# ---------- Прогноз ----------
st.header("1. Прогноз цены")
st.write("Целевая валюта датасета — **индийские рупии (INR)**; ниже также перевод в $ и ₽.")
tab_form, tab_csv = st.tabs(["Ввод признаков", "CSV-файл"])

with tab_form:
    with st.form("car"):
        left, right = st.columns(2)

        with left:
            year = st.number_input("Год выпуска", value=2015)
            km_driven = st.number_input("Пробег, км", value=50_000)
            mileage = st.number_input("Расход (км/л)", value=18.0, step=0.1)
            engine = st.number_input("Объём двигателя, CC", value=1200)
            max_power = st.number_input("Мощность, bhp", value=80.0, step=0.1)

        with right:
            seats = st.selectbox("Мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)
            fuel = st.selectbox("Топливо", ["Diesel", "Petrol", "CNG", "LPG"])
            seller_type = st.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
            transmission = st.selectbox("КПП", ["Manual", "Automatic"])
            owner = st.selectbox(
                "Владелец",
                [
                    "First Owner",
                    "Second Owner",
                    "Third Owner",
                    "Fourth & Above Owner",
                    "Test Drive Car",
                ],
            )

        submitted = st.form_submit_button("Предсказать цену")

    if submitted:
        row = pd.DataFrame(
            [
                {
                    "year": year,
                    "km_driven": km_driven,
                    "mileage": mileage,
                    "engine": engine,
                    "max_power": max_power,
                    "fuel": fuel,
                    "seller_type": seller_type,
                    "transmission": transmission,
                    "owner": owner,
                    "seats": seats,
                }
            ]
        )
        pred = float(model.predict(row[feature_cols])[0])
        show_price_metrics(pred)

with tab_csv:
    if SAMPLE_CSV_PATH.exists():
        st.download_button(
            "Скачать пример CSV",
            data=SAMPLE_CSV_PATH.read_bytes(),
            file_name="sample_cars.csv",
            mime="text/csv",
            on_click="ignore",
        )

    uploaded = st.file_uploader("CSV с признаками автомобилей", type="csv")
    st.caption("Нужны колонки: " + ", ".join(feature_cols))
    st.caption("Числа уже без единиц (`bhp`, `kmpl` и т.п.), как после предобработки в ноутбуке.")

    if uploaded is None:
        st.info("Загрузите CSV — модель из pickle сделает прогноз.")
    else:
        batch = pd.read_csv(uploaded)
        missing = [c for c in feature_cols if c not in batch.columns]

        if missing:
            st.error(f"В файле нет колонок: {', '.join(missing)}")
        else:
            out = batch.copy()
            out["predicted_price_inr"] = model.predict(batch[feature_cols])
            out["predicted_price_usd"] = out["predicted_price_inr"] * INR_TO_USD
            out["predicted_price_rub"] = out["predicted_price_inr"] * INR_TO_RUB

            st.metric("Объектов", len(out))
            st.caption(f"Курс: 1 ₹ ≈ {INR_TO_USD} $ ≈ {INR_TO_RUB} ₽ (ориентировочно)")
            st.dataframe(out, hide_index=True)
            st.download_button(
                "Скачать прогнозы",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name="price_predictions.csv",
                mime="text/csv",
                on_click="ignore",
            )

# ---------- Коэффициенты ----------
st.header("2. Веса модели")
coefs = get_model_coefs(model)
coefs_sorted = coefs.reindex(coefs.abs().sort_values(ascending=False).index)

coef_left, coef_mid, coef_right = st.columns([1, 2, 1])
with coef_mid:
    st.dataframe(coefs_sorted.to_frame(), hide_index=False, height=320)

fig, ax = plt.subplots(figsize=(PLOT_W, max(3.2, min(6.5, len(coefs_sorted) * 0.18))))
coefs_sorted.iloc[::-1].plot(kind="barh", ax=ax, legend=False)
ax.set_title("Коэффициенты Ridge (|β| по убыванию)")
ax.set_xlabel("coefficient")
show_plot(fig, center=True)

# ---------- EDA ----------
st.header("3. EDA")
st.write(f"Train после обработки (как в ноутбуке): `{df_eda.shape}`")

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots(figsize=(PLOT_W, PLOT_H))
    sns.histplot(df_eda["selling_price"], bins=40, ax=ax)
    ax.set_title("Распределение selling_price (INR)")
    show_plot(fig)

    fig, ax = plt.subplots(figsize=(PLOT_W, PLOT_H))
    sns.histplot(df_eda["year"], bins=30, ax=ax)
    ax.set_title("Распределение year")
    show_plot(fig)

with col2:
    fig, ax = plt.subplots(figsize=(PLOT_W, PLOT_H))
    sns.histplot(df_eda["max_power"], bins=40, ax=ax)
    ax.set_title("Распределение max_power")
    show_plot(fig)

    fig, ax = plt.subplots(figsize=(PLOT_W, PLOT_H))
    sns.boxplot(data=df_eda, x="fuel", y="selling_price", ax=ax)
    ax.set_title("Цена по типу топлива")
    ax.tick_params(axis="x", rotation=30)
    show_plot(fig)

fig, ax = plt.subplots(figsize=(PLOT_W, PLOT_H + 0.4))
sns.heatmap(df_eda.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
ax.set_title("Корреляции числовых признаков")
show_plot(fig, center=True)
