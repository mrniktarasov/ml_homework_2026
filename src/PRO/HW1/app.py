from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import re
import seaborn as sns
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model.pickle"
TRAIN_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"

# модель предсказывает цену в индийских рупиях (INR).
# курсы на конец ноября 2026.
INR_TO_USD = 0.0108
INR_TO_RUB = 0.88

BRANDS = [
    "Ambassador", "Ashok", "Audi", "BMW", "Chevrolet", "Daewoo", "Datsun",
    "Fiat", "Force", "Ford", "Honda", "Hyundai", "Isuzu", "Jaguar", "Jeep",
    "Kia", "Land", "Lexus", "MG", "Mahindra", "Maruti", "Mercedes-Benz",
    "Mitsubishi", "Nissan", "Opel", "Peugeot", "Renault", "Skoda", "Tata",
    "Toyota", "Volkswagen", "Volvo",
]

PLOT_W = 5.0
PLOT_H = 3.2


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Тот же FE, что в ноутбуке перед pickle."""
    out = df.copy()
    out["hp_per_liter"] = out["max_power"] / (out["engine"] / 1000.0)
    out["year_sq"] = out["year"] ** 2
    out["km_per_year"] = out["km_driven"] / np.maximum(2021 - out["year"], 1)
    out["log_km"] = np.log1p(out["km_driven"])
    out["log_max_power"] = np.log1p(out["max_power"])
    out["is_first_owner"] = (out["owner"] == "First Owner").astype(int)
    return out


def extract_first_number(series: pd.Series) -> pd.Series:
    return series.astype(str).str.extract(r"(\d+\.?\d*)", expand=False).astype(float)


def parse_torque(val):
    if pd.isna(val):
        return np.nan, np.nan

    s = str(val).lower().replace(",", "")
    s = re.sub(r"\+/-?\s*\d+", "", s)
    nums = re.findall(r"\d+\.?\d*", s)

    if not nums:
        return np.nan, np.nan

    if "nm" in s:
        m = re.search(r"(\d+\.?\d*)\s*nm", s)
        torque = float(m.group(1)) if m else float(nums[0])
    elif "kgm" in s:
        torque = float(nums[0]) * 9.8
    else:
        torque = float(nums[0])

    if not any(tok in s for tok in ("rpm", "@", " at ")):
        return torque, np.nan

    rng = re.search(r"(\d+)\s*-\s*(\d+)", s)
    max_rpm = float(rng.group(2) if rng else nums[-1])

    return torque, max_rpm


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_eda_data():
    """Train: дубли, torque => Nm/rpm, медианы, марка из name."""
    df = pd.read_csv(TRAIN_URL).copy()
    cols = df.columns.drop("selling_price")
    df = df.drop_duplicates(subset=cols, keep="first", ignore_index=True)

    for col in ["mileage", "engine", "max_power"]:
        df[col] = extract_first_number(df[col])

    parsed = df["torque"].apply(parse_torque)
    df["torque"] = parsed.str[0].astype(float)
    df["max_torque_rpm"] = parsed.str[1].astype(float)

    fill_values = {
        "mileage": df["mileage"].median(),
        "engine": df["engine"].median(),
        "max_power": df["max_power"].median(),
        "torque": df["torque"].median(),
        "max_torque_rpm": df["max_torque_rpm"].median(),
        "seats": df["seats"].median(),
    }
    df = df.fillna(value=fill_values)

    df[["engine", "seats"]] = df[["engine", "seats"]].astype(int)
    df["name"] = df["name"].astype(str).str.split().str[0]

    return df


def get_model_coefs(model):
    reg = model.regressor_ if hasattr(model, "regressor_") else model
    ridge = reg.named_steps["model"]
    pre = reg.named_steps["pre"]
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


def prepare_for_model(df: pd.DataFrame, feature_cols) -> pd.DataFrame:
    fe = add_features(df)

    return fe[feature_cols]


st.set_page_config(page_title="Прогноз цены авто (PRO)", layout="wide")
st.title("Прогноз цены подержанного автомобиля (PRO)")
st.caption("Инференс из `model.pickle` (FE + StandardScaler + OneHotEncoder + Ridge, log-target)")

if not MODEL_PATH.exists():
    st.error("Нет файла `model.pickle`")
    st.stop()

model = load_model()
feature_cols = list(model.feature_names_in_)
df_eda = load_eda_data()

# Прогноз
st.header("1. Прогноз цены")
st.write("Целевая валюта датасета — **индийские рупии (INR)**; ниже также перевод в $ и ₽.")
tab_form, tab_csv = st.tabs(["Ввод признаков", "CSV-файл"])

with tab_form:
    with st.form("car"):
        left, right = st.columns(2)

        with left:
            name = st.selectbox("Марка (name)", BRANDS, index=BRANDS.index("Maruti") if "Maruti" in BRANDS else 0)
            year = st.number_input("Год выпуска", value=2015)
            km_driven = st.number_input("Пробег, км", value=50_000)
            mileage = st.number_input("Расход (км/л)", value=18.0, step=0.1)
            engine = st.number_input("Объём двигателя, CC", value=1200)
            max_power = st.number_input("Мощность, bhp", value=80.0, step=0.1)
            torque = st.number_input("Крутящий момент, Nm", value=160.0, step=0.1)
            max_torque_rpm = st.number_input("max_torque_rpm", value=3000)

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
                    "name": name,
                    "year": year,
                    "km_driven": km_driven,
                    "mileage": mileage,
                    "engine": engine,
                    "max_power": max_power,
                    "torque": torque,
                    "max_torque_rpm": max_torque_rpm,
                    "fuel": fuel,
                    "seller_type": seller_type,
                    "transmission": transmission,
                    "owner": owner,
                    "seats": seats,
                }
            ]
        )
        pred = float(model.predict(prepare_for_model(row, feature_cols))[0])
        show_price_metrics(pred)

with tab_csv:
    base_hint = [
        "name", "year", "km_driven", "fuel", "seller_type", "transmission",
        "owner", "mileage", "engine", "max_power", "torque", "seats", "max_torque_rpm",
    ]
    uploaded = st.file_uploader("CSV с признаками автомобилей", type="csv")
    st.caption(
        "Нужны базовые колонки (FE считается в приложении): " + ", ".join(base_hint)
    )

    if uploaded is None:
        st.info("Загрузите CSV — модель из pickle сделает прогноз.")
    else:
        batch = pd.read_csv(uploaded)
        missing = [c for c in base_hint if c not in batch.columns]

        if missing:
            st.error(f"В файле нет колонок: {', '.join(missing)}")
        else:
            out = batch.copy()
            preds = model.predict(prepare_for_model(batch, feature_cols))
            out["predicted_price_inr"] = preds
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

# Коэффициенты
st.header("2. Веса модели")
coefs = get_model_coefs(model)
coefs_sorted = coefs.reindex(coefs.abs().sort_values(ascending=False).index)

st.dataframe(coefs_sorted.to_frame(), hide_index=False)

fig, ax = plt.subplots(figsize=(8, max(5.0, min(12.0, len(coefs_sorted) * 0.22))))
coefs_sorted.iloc[::-1].plot(kind="barh", ax=ax, legend=False)
ax.set_title("Коэффициенты Ridge (|β| по убыванию)")
ax.set_xlabel("coefficient")
st.pyplot(fig, use_container_width=False)
plt.close(fig)

# EDA
st.header("3. EDA")
st.write(f"Train после обработки: `{df_eda.shape}`")

col1, col2 = st.columns(2, gap="medium")

with col1:
    fig, ax = plt.subplots(figsize=(PLOT_W, PLOT_H))
    sns.histplot(df_eda["selling_price"], bins=40, ax=ax)
    ax.set_title("Распределение selling_price (INR)")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(PLOT_W, PLOT_H))
    sns.histplot(df_eda["year"], bins=30, ax=ax)
    ax.set_title("Распределение year")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with col2:
    fig, ax = plt.subplots(figsize=(PLOT_W, PLOT_H))
    sns.histplot(df_eda["max_power"], bins=40, ax=ax)
    ax.set_title("Распределение max_power")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(PLOT_W, PLOT_H))
    sns.boxplot(data=df_eda, x="fuel", y="selling_price", ax=ax)
    ax.set_title("Цена по типу топлива")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(df_eda.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
ax.set_title("Корреляции числовых признаков")
fig.tight_layout()
st.pyplot(fig, use_container_width=False)
plt.close(fig)
