"""
app.py  —  the Streamlit web page.

Streamlit turns this Python file into a website. Every st.something(...) call
draws one thing on the page (st.title = heading, st.slider = slider,
st.selectbox = dropdown, st.button = button). Each time someone changes an
input, Streamlit re-runs this file top to bottom and redraws the page.

Run it on your computer with:   streamlit run app.py
"""

import gzip
import pickle
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hotel Cancellation Predictor", page_icon="🏨", layout="wide")

HERE = Path(__file__).parent


# ---------------------------------------------------------------- Load the saved model + info
@st.cache_resource  # load once, not on every click
def load_pickle(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open  # .gz = zipped pickle
    with opener(path, "rb") as f:
        return pickle.load(f)


try:
    model = load_pickle(HERE / "random_forest_model.pkl.gz")
    info = load_pickle(HERE / "data_info.pkl")
except Exception as e:
    st.error(
        "Could not load the model files. Make sure random_forest_model.pkl.gz and data_info.pkl "
        f"are in the same folder as app.py.\n\n{e}"
    )
    st.stop()

EXPECTED = info["expected_columns"]
OPTIONS = info["categorical_options"]
RANGES = info["numeric_ranges"]
SCORES = info["scores"]

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def int_slider(label, col, **kw):
    r = RANGES[col]
    return st.slider(label, int(r["min"]), int(r["max"]), int(r["default"]), **kw)


# ---------------------------------------------------------------- Header
st.title("🏨 Hotel Booking Cancellation Predictor")
st.write(
    "Enter a reservation's details and our **Random Forest** model estimates the chance that "
    "the guest will **cancel**. Revenue managers can use this to plan overbooking and room "
    "inventory, and operations can plan staffing around expected occupancy."
)

tab_predict, tab_model, tab_data = st.tabs(["🔮 Predict", "📊 Model performance", "📁 About the data"])

# ---------------------------------------------------------------- Tab 1: Predict
with tab_predict:
    st.subheader("1. Enter the reservation")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Booking**")
        lead_time = int_slider("Lead time (days between booking and arrival)", "lead_time")
        avg_price = st.number_input(
            "Average price per room (€)", min_value=0.0, max_value=float(RANGES["avg_price_per_room"]["max"]),
            value=float(RANGES["avg_price_per_room"]["default"]), step=5.0,
        )
        market_segment = st.selectbox("Market segment (how they booked)", OPTIONS["market_segment_type"],
                                      index=OPTIONS["market_segment_type"].index("Online")
                                      if "Online" in OPTIONS["market_segment_type"] else 0)
        special_requests = int_slider("Number of special requests", "no_of_special_requests")

    with c2:
        st.markdown("**Stay**")
        arrival_year = st.selectbox("Arrival year", [2017, 2018], index=1)
        arrival_month = st.selectbox("Arrival month", list(range(1, 13)), index=5,
                                     format_func=lambda m: MONTHS[m - 1])
        arrival_date = st.slider("Arrival day of month", 1, 31, 15)
        weekend_nights = int_slider("Weekend nights", "no_of_weekend_nights")
        week_nights = int_slider("Week nights", "no_of_week_nights")
        room_type = st.selectbox("Room type reserved", OPTIONS["room_type_reserved"])
        meal_plan = st.selectbox("Meal plan", OPTIONS["type_of_meal_plan"])

    with c3:
        st.markdown("**Guest**")
        adults = int_slider("Adults", "no_of_adults")
        children = int_slider("Children", "no_of_children")
        parking = st.checkbox("Needs a parking space")
        repeated = st.checkbox("Repeat guest")
        prev_cancel = int_slider("Previous cancellations", "no_of_previous_cancellations")
        prev_kept = int_slider("Previous bookings NOT canceled", "no_of_previous_bookings_not_canceled")

    raw = {
        "no_of_adults": adults,
        "no_of_children": children,
        "no_of_weekend_nights": weekend_nights,
        "no_of_week_nights": week_nights,
        "type_of_meal_plan": meal_plan,
        "required_car_parking_space": int(parking),
        "room_type_reserved": room_type,
        "lead_time": lead_time,
        "arrival_year": arrival_year,
        "arrival_month": arrival_month,
        "arrival_date": arrival_date,
        "market_segment_type": market_segment,
        "repeated_guest": int(repeated),
        "no_of_previous_cancellations": prev_cancel,
        "no_of_previous_bookings_not_canceled": prev_kept,
        "avg_price_per_room": avg_price,
        "no_of_special_requests": special_requests,
    }

    st.subheader("2. Get the prediction")
    if st.button("Predict cancellation risk", type="primary"):
        # Same encoding as training: one-hot the text columns, then line the columns up
        # with the training columns (any dummy column not chosen = 0).
        row = pd.get_dummies(pd.DataFrame([raw]))
        row = row.reindex(columns=EXPECTED, fill_value=0)

        p_cancel = model.predict_proba(row)[0][1]
        if p_cancel >= 0.5:
            st.error(f"### ⚠️ Likely to CANCEL  ({p_cancel:.0%} chance)")
            st.write("Suggested action: send a reminder or confirmation offer, and count this room "
                     "as available for overbooking.")
        else:
            st.success(f"### ✅ Likely to KEEP the booking  ({1 - p_cancel:.0%} chance)")
            st.write("Suggested action: treat this room as occupied when planning staff and inventory.")
        st.progress(float(p_cancel), text=f"Cancellation probability: {p_cancel:.1%}")
    else:
        st.caption("Try it: set lead time to 300 days with 0 special requests, then to 10 days with 2 requests.")

# ---------------------------------------------------------------- Tab 2: Model performance
with tab_model:
    st.subheader("Random Forest (100 trees), 80/20 stratified train-test split")
    m = st.columns(6)
    m[0].metric("Train accuracy", f"{SCORES['train_accuracy']:.1%}")
    m[1].metric("Test accuracy", f"{SCORES['test_accuracy']:.1%}")
    m[2].metric("Precision", f"{SCORES['precision']:.1%}")
    m[3].metric("Recall", f"{SCORES['recall']:.1%}")
    m[4].metric("F1 score", f"{SCORES['f1']:.3f}")
    m[5].metric("ROC AUC", f"{SCORES['auc']:.3f}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Confusion matrix (test set)**")
        st.table(pd.DataFrame(
            info["confusion_matrix"],
            index=["Actual: Not canceled", "Actual: Canceled"],
            columns=["Predicted: Not canceled", "Predicted: Canceled"],
        ))
        st.caption("We chose Random Forest over Logistic Regression because it had the higher F1 score "
                   "on the test set. Training accuracy is higher than test accuracy, a sign of some "
                   "overfitting, but test performance is still strong.")
    with right:
        st.markdown("**Top 10 features**")
        imp = pd.DataFrame(
            {"Feature": list(info["feature_importance"]), "Importance": list(info["feature_importance"].values())}
        )
        chart = (
            alt.Chart(imp)
            .mark_bar()
            .encode(x="Importance:Q", y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)))
            .properties(height=320)
        )
        st.altair_chart(chart, use_container_width=True)
        st.caption("Lead time (how far ahead people book) is the strongest predictor of cancellation. "
                   "Arrival month and day are left out of this chart, as in our notebook.")

# ---------------------------------------------------------------- Tab 3: About the data
with tab_data:
    counts = info["class_counts"]
    st.subheader("Hotel Reservations dataset (Kaggle)")
    st.write(
        f"{info['n_rows']:,} bookings, 19 columns. "
        f"**{counts.get('Not_Canceled', 0):,} not canceled** vs **{counts.get('Canceled', 0):,} canceled** "
        "(about 67% / 33%)."
    )
    st.markdown(
        "**Preparation steps**\n"
        "- Dropped `Booking_ID` (just an ID number)\n"
        "- Target: `booking_status` → Canceled = 1, Not canceled = 0\n"
        "- Filled any missing values (most common value for text, median for numbers)\n"
        "- One-hot encoded meal plan, room type and market segment (`drop_first=True`)\n"
        "- Stratified 80/20 split so train and test keep the same 67/33 mix"
    )
    st.markdown(
        "**Responsible use:** the model supports staff decisions. It should not be used to "
        "automatically deny reservations or treat guests differently, and its accuracy should be "
        "monitored over time."
    )
