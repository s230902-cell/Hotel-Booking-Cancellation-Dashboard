
# ============================================================
# HOTEL BOOKING CANCELLATION & DEMAND DASHBOARD
# STREAMLIT APPLICATION
# ============================================================

import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import os



# ------------------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="Hotel Booking Dashboard",
    page_icon="🏨",
    layout="wide"
)

st.title("🏨 Hotel Booking Cancellation & Demand Dashboard")
st.markdown(
    "Analyze hotel booking patterns, cancellation trends "
    "and cancellation risk."
)

# ------------------------------------------------------------
# LOAD DATA AND MODEL
# ------------------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("data/hotel_bookings_cleaned.csv")
@st.cache_resource
def load_model():
    return joblib.load("data/hotel_cancellation_model.pkl")

if not os.path.exists("data/hotel_bookings_cleaned.csv"):
    st.error("Cleaned dataset not found. Save df_cleaned as hotel_bookings_cleaned.csv.")
    st.stop()

if not os.path.exists("data/hotel_cancellation_model.pkl"):
    st.error("Model file not found. Run the Logistic Regression training first.")
    st.stop()
    

df = load_data()
model = load_model()

# Convert month column to an ordered category for charts
month_order = [
    'January', 'February', 'March', 'April',
    'May', 'June', 'July', 'August',
    'September', 'October', 'November', 'December'
]

# ------------------------------------------------------------
# SIDEBAR FILTERS
# ------------------------------------------------------------

st.sidebar.header("Dashboard Filters")

hotel_options = ["All"] + sorted(df["hotel"].dropna().unique().tolist())

selected_hotel = st.sidebar.selectbox(
    "Select Hotel",
    hotel_options
)

if selected_hotel == "All":
    filtered_df = df.copy()
else:
    filtered_df = df[df["hotel"] == selected_hotel].copy()

# ------------------------------------------------------------
# KEY PERFORMANCE INDICATORS
# ------------------------------------------------------------

st.subheader("📊 Booking Overview")

total_bookings = len(filtered_df)

canceled_bookings = (
    filtered_df["is_canceled"] == 1
).sum()

not_canceled = (
    filtered_df["is_canceled"] == 0
).sum()

cancellation_rate = (
    canceled_bookings / total_bookings * 100
    if total_bookings > 0 else 0
)

avg_adr = filtered_df["adr"].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Bookings", f"{total_bookings:,}")
col2.metric("Canceled Bookings", f"{canceled_bookings:,}")
col3.metric("Cancellation Rate", f"{cancellation_rate:.2f}%")
col4.metric("Average ADR", f"{avg_adr:.2f}")

st.divider()

# ------------------------------------------------------------
# CANCELLATION DISTRIBUTION
# ------------------------------------------------------------

st.subheader("1. Booking Cancellation Distribution")

status_data = pd.DataFrame({
    "Status": ["Not Canceled", "Canceled"],
    "Bookings": [not_canceled, canceled_bookings]
})

fig1 = px.pie(
    status_data,
    names="Status",
    values="Bookings",
    hole=0.45,
    title="Booking Status Distribution"
)

fig1.update_traces(textinfo="label+percent+value")
st.plotly_chart(fig1, use_container_width=True)

# ------------------------------------------------------------
# HOTEL-WISE CANCELLATION
# ------------------------------------------------------------

st.subheader("2. Hotel-wise Cancellation Rate")

hotel_data = filtered_df.groupby("hotel", as_index=False).agg(
    cancellation_rate=("is_canceled", "mean")
)

hotel_data["cancellation_rate"] *= 100

fig2 = px.bar(
    hotel_data,
    x="hotel",
    y="cancellation_rate",
    text="cancellation_rate",
    title="Cancellation Rate by Hotel",
    labels={
        "hotel": "Hotel Type",
        "cancellation_rate": "Cancellation Rate (%)"
    }
)

fig2.update_traces(
    texttemplate="%{text:.2f}%",
    textposition="outside"
)

st.plotly_chart(fig2, use_container_width=True)

# ------------------------------------------------------------
# MONTH-WISE CANCELLATION
# ------------------------------------------------------------

st.subheader("3. Monthly Cancellation Trend")

month_data = filtered_df.groupby(
    "arrival_date_month", as_index=False
).agg(
    cancellation_rate=("is_canceled", "mean")
)

month_data["cancellation_rate"] *= 100

month_data["arrival_date_month"] = pd.Categorical(
    month_data["arrival_date_month"],
    categories=month_order,
    ordered=True
)

month_data = month_data.sort_values("arrival_date_month")

fig3 = px.line(
    month_data,
    x="arrival_date_month",
    y="cancellation_rate",
    markers=True,
    title="Monthly Cancellation Rate",
    labels={
        "arrival_date_month": "Arrival Month",
        "cancellation_rate": "Cancellation Rate (%)"
    }
)

st.plotly_chart(fig3, use_container_width=True)

# ------------------------------------------------------------
# MARKET SEGMENT ANALYSIS
# ------------------------------------------------------------

st.subheader("4. Market Segment Analysis")

market_data = filtered_df.groupby(
    "market_segment", as_index=False
).agg(
    cancellation_rate=("is_canceled", "mean")
)

market_data["cancellation_rate"] *= 100

fig4 = px.bar(
    market_data,
    x="market_segment",
    y="cancellation_rate",
    title="Cancellation Rate by Market Segment",
    labels={
        "market_segment": "Market Segment",
        "cancellation_rate": "Cancellation Rate (%)"
    }
)

fig4.update_layout(xaxis_tickangle=-30)

st.plotly_chart(fig4, use_container_width=True)

# ------------------------------------------------------------
# ADR ANALYSIS
# ------------------------------------------------------------

st.subheader("5. Average Daily Rate Analysis")

fig5 = px.histogram(
    filtered_df,
    x="adr",
    nbins=50,
    title="ADR Distribution",
    labels={"adr": "Average Daily Rate"}
)

st.plotly_chart(fig5, use_container_width=True)

# ------------------------------------------------------------
# CANCELLATION PREDICTION
# ------------------------------------------------------------

st.divider()

st.subheader("6. Booking Cancellation Risk Prediction")

st.write(
    "Enter booking details to estimate the cancellation "
    "probability using the trained Logistic Regression model."
)

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        hotel = st.selectbox(
            "Hotel",
            ["City Hotel", "Resort Hotel"]
        )

        lead_time = st.number_input(
            "Lead Time (days)",
            min_value=0,
            max_value=1000,
            value=30
        )

        adults = st.number_input(
            "Number of Adults",
            min_value=0,
            max_value=20,
            value=2
        )

        children = st.number_input(
            "Number of Children",
            min_value=0,
            max_value=10,
            value=0
        )

        weekend_nights = st.number_input(
            "Weekend Nights",
            min_value=0,
            max_value=20,
            value=1
        )

        week_nights = st.number_input(
            "Week Nights",
            min_value=0,
            max_value=50,
            value=2
        )

        arrival_year = st.selectbox(
            "Arrival Year",
            [2015, 2016, 2017]
        )

        arrival_month = st.selectbox(
            "Arrival Month",
            month_order
        )

        arrival_day = st.number_input(
            "Arrival Day",
            min_value=1,
            max_value=31,
            value=15
        )

        meal = st.selectbox(
            "Meal",
            ["BB", "FB", "HB", "SC", "Undefined"]
        )

        market_segment = st.selectbox(
            "Market Segment",
            [
                "Online TA", "Offline TA/TO", "Direct",
                "Groups", "Corporate", "Complementary",
                "Aviation", "Undefined"
            ]
        )

    with col2:
        distribution_channel = st.selectbox(
            "Distribution Channel",
            ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]
        )

        reserved_room_type = st.selectbox(
            "Reserved Room Type",
            list("ABCDEFGHIL")
        )

        deposit_type = st.selectbox(
            "Deposit Type",
            ["No Deposit", "Non Refund", "Refundable"]
        )

        customer_type = st.selectbox(
            "Customer Type",
            ["Transient", "Contract", "Transient-Party", "Group"]
        )

        is_repeated_guest = st.selectbox(
            "Repeat Guest",
            [0, 1]
        )

        previous_cancellations = st.number_input(
            "Previous Cancellations",
            min_value=0,
            max_value=100,
            value=0
        )

        previous_bookings = st.number_input(
            "Previous Bookings Not Canceled",
            min_value=0,
            max_value=100,
            value=0
        )

        booking_changes = st.number_input(
            "Booking Changes",
            min_value=0,
            max_value=50,
            value=0
        )

        agent = st.number_input(
            "Agent ID (0 if none)",
            min_value=0,
            max_value=1000,
            value=0
        )

        company = st.number_input(
            "Company ID (0 if none)",
            min_value=0,
            max_value=1000,
            value=0
        )

        adr = st.number_input(
            "ADR",
            min_value=0.0,
            max_value=10000.0,
            value=100.0
        )

        parking = st.number_input(
            "Required Car Parking Spaces",
            min_value=0,
            max_value=10,
            value=0
        )

        special_requests = st.number_input(
            "Special Requests",
            min_value=0,
            max_value=5,
            value=0
        )

        waiting_days = st.number_input(
            "Days in Waiting List",
            min_value=0,
            max_value=500,
            value=0
        )

    predict_button = st.form_submit_button(
        "Predict Cancellation Risk"
    )

if predict_button:

    # Construct prediction input with the same features used in training
    input_data = pd.DataFrame([{
        "hotel": hotel,
        "lead_time": lead_time,
        "arrival_date_year": arrival_year,
        "arrival_date_month": arrival_month,
        "arrival_date_week_number": 1,
        "arrival_date_day_of_month": arrival_day,
        "stays_in_weekend_nights": weekend_nights,
        "stays_in_week_nights": week_nights,
        "adults": adults,
        "children": children,
        "babies": 0,
        "meal": meal,
        "country": "PRT",
        "market_segment": market_segment,
        "distribution_channel": distribution_channel,
        "is_repeated_guest": is_repeated_guest,
        "previous_cancellations": previous_cancellations,
        "previous_bookings_not_canceled": previous_bookings,
        "reserved_room_type": reserved_room_type,
        "assigned_room_type": reserved_room_type,
        "booking_changes": booking_changes,
        "deposit_type": deposit_type,
        "agent": agent,
        "company": company,
        "days_in_waiting_list": waiting_days,
        "customer_type": customer_type,
        "adr": adr,
        "required_car_parking_spaces": parking,
        "total_of_special_requests": special_requests
    }])

    # Compute engineered feature lead_time_group expected by model
    lead_bins = [-1, 7, 30, 90, 180, 365, float('inf')]
    lead_labels = ['0-7 days', '8-30 days', '31-90 days', '91-180 days', '181-365 days', 'above 365 days']
    input_data['lead_time_group'] = pd.cut(input_data['lead_time'], bins=lead_bins, labels=lead_labels)

    try:
        probability = model.predict_proba(input_data)[0][1]

        st.metric(
            "Estimated Cancellation Probability",
            f"{probability * 100:.2f}%"
        )

        
    except Exception as e:
        st.error(f"Prediction error: {e}")

# ------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------

st.divider()

st.markdown(
    "**Hotel Booking Cancellation & Demand Dashboard**  \n"
    "Developed using Python, Pandas, Plotly, Scikit-learn and Streamlit."
)
