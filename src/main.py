import pandas as pd 
#load and display dataset
df=pd.read_csv("data/hotel_bookings.csv")
print("dataset Shape:", df.shape)
print("\nFirst 5 Records:")
print(df.head())

#finding missing values
print("\nAll column Names:")
print(df.columns.tolist())

#dataset information
print("\nDataset Information:")
df.info()

#calculation missing values 
print("/nMissing Values:")
print(df.isnull().sum())

#calculation missing percentage
missing_values = df.isnull().sum()
missing_percentage=(missing_values/len(df))*100
missing_summary=pd.DataFrame({
    "Missing Values":missing_values,
    "Missing Percentage":missing_percentage
})
print("\nMissing Value Summary:")
print(missing_summary[missing_summary["Missing Values"]>0])

#checking duplicates
duplicate_count=df.duplicated().sum()
print("\nDuplicate Records:",duplicate_count)

#inspecting duplicates
print("\nSample Duplicate Records:")
print(df[df.duplicated()].head())

#effect of removing duplicates
df_without_duplicates=df.drop_duplicates()
print("\nOriginal Dataset Rows:",len(df))
print("Rows After Removing Duplicates:",len(df_without_duplicates))
print("Removed Rows:",len(df) - len(df_without_duplicates))

#handling duplicates
df_cleaned=df.drop_duplicates().copy()
print("\ndataset after removing duplicates:")
print("Rows:",df_cleaned.shape[0])
print("Columns:",df_cleaned.shape[1])
print("\nRemaining Duplicate Records:")
print(df_cleaned.duplicated().sum())

#handling missing values of children
print("\nREcords with missing children values:")
print(df_cleaned[df_cleaned["children"].isnull()])

df_cleaned["children"]=df_cleaned["children"].fillna(0)
print("\nMissing Children Values After Cleaning:")
print(df_cleaned["children"].isnull().sum())

#finding missing values of country after removing duplicates
print("\nMissing Country Values:")
print(df_cleaned["country"].isnull().sum())
print("\nSample Records with Missing Country:")
print(df_cleaned[df_cleaned["country"].isnull()].head())
#488 to 452

#replace missing country values with unknown(categorial missing-value imputation)
df_cleaned["country"] = df_cleaned["country"].fillna("Unknown")
print("\nMissing country values after cleaning:")
print(df_cleaned["country"].isnull().sum())
print("Unkown Country Records:",(df_cleaned["country"] == "Unkown").sum())

#verification of country missing values
print("Dataset shape:",df.shape)
print("\nMissing values:")
print(df.isnull().sum().sum())
print("\nCountry value counts:")
print(df["country"].value_counts().head(10))

#missing values in every column
missing_values = df.isnull().sum()
missing_data=missing_values[missing_values>0]
print("columns with missing values:")
print(missing_data.sort_values(ascending=False))

print("Missing country:",df['country'].isnull().sum())
print("Unknown country:",
(df['country']=='Unkown Country').sum())
print("Missing children:",df['children'].isnull().sum())
print("\nChildren missing records:")
print(df[df['children'].isnull()])

#comparing both dataframes
print("Original Dataframe:")
print("Shape:",df.shape)
print("Missing country:",df['country'].isnull().sum())

print("\nCleaned Dataframe:")
print("Shape:",df_cleaned.shape)
print("Missing country:", df_cleaned['country'].isnull().sum())

#missing values in cleaned dataset set
print("cleaned dataset missing values")
print(df_cleaned.isnull().sum())
print("\ntotal missing values:")
print(df_cleaned.isnull().sum().sum())
print("\ncleaned dataset shape:")
print(df_cleaned.shape)

print("agent column")
print("unique values:",df_cleaned['agent'].nunique())
print("\ncompany ")
print("unique values:",df_cleaned['company'].nunique())
print(df_cleaned['company'].value_counts().head(10))

#handling agent and company missing values
df_cleaned['agent']=df_cleaned['agent'].fillna(0)
df_cleaned['company']=df_cleaned['company'].fillna(0)
print("missing values after cleaning:")
print(df_cleaned.isnull().sum())
print("\nTotal missing values:",df_cleaned.isnull().sum().sum())

#data type conversion
df_cleaned ['reservation_status_date']=pd.to_datetime(df_cleaned['reservation_status_date'])
df_cleaned['children']=df_cleaned['children'].astype(int)
df_cleaned['agent']=df_cleaned['agent'].astype(int)
df_cleaned['company']=df_cleaned['company'].astype(int)
print(df_cleaned.dtypes)

#verification
print("Original dataset:",df.shape)
print("cleaned dataset:",df_cleaned.shape)

print("\noriginal missing values:",df.isnull().sum().sum())
print("cleaned missing values:",df_cleaned.isnull().sum().sum())

print("\noriginal duplicates:",df.duplicated().sum())
print("cleaned duplicates:",df_cleaned.duplicated().sum())

print("\ncleaned data types:")
print(df_cleaned.dtypes)

# Save cleaned dataset for Streamlit dashboard
df_cleaned.to_csv(
    "data/hotel_bookings_cleaned.csv",
    index=False
)

print("Cleaned dataset saved successfully!")

#EDA statiscical summary
print("\nNumerical statistical summary")
print(df_cleaned.describe().to_string())

print("\nCategorial statistical summary")
print(df_cleaned.describe(include='str').to_string())

#cancellation analysis
print("\ncancellation analysis")
cancellation_counts=df_cleaned['is_canceled'].value_counts()

print("\nCancellation Counts:")
print(cancellation_counts)

print("\nCancellation Percentages:")
print(df_cleaned['is_canceled'].value_counts(normalize=True)*100)

#cancellation by hotel type
print("\nCancellations by hotel")
hotel_cancellation=df_cleaned.groupby('hotel')['is_canceled'].value_counts()
print(hotel_cancellation)

hotel_cancellation_rate=(df_cleaned.groupby('hotel')['is_canceled'].mean()*100)
print("\nHotel cancellation rate")
print(hotel_cancellation_rate.round(2))

#monthly cancellation analysis
monthly_cancellations=(df_cleaned.groupby('arrival_date_month')['is_canceled'].mean()*100)
print("\nMonth wise cancellation rates")
print(monthly_cancellations.round(2))

#lead time analysis
print("\nlead time analysis started ")
print(df_cleaned['lead_time'].head())
print("lead time analysis ended")
print("lead time analysis")
bins=[-1,7,30,90,180,365,float('inf')]
labels = ['0-7 days',
'8-30 days',
'31-90 days',
'91-180 days',
'181-365 days',
'above 365 days']
df_cleaned['lead_time_group']=pd.cut(
    df_cleaned['lead_time'],
    bins=bins,
    labels=labels
)
lead_time_analysis=df_cleaned.groupby(
    'lead_time_group',
    observed=False
).agg(
    total_bookings=('is_canceled','count'),
    canceled_bookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
lead_time_analysis['cancellation_rate']*=100
print("\nLead Time wise cancellation analysis:")
print(lead_time_analysis.round(2).to_string())

#market segment analysis
print("\nMarket segment analysis")
market_analysis = df_cleaned.groupby('market_segment').agg(
    total_bookings=('is_canceled','count'),
    canceled_bookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
market_analysis['cancellation_rate']*=100
print(market_analysis.round(2).to_string())
print("\nAnalysis completed")

#deposit type analysis
print("\nDeposit type Analysis")
deposit_analysis=df_cleaned.groupby('deposit_type').agg(
    total_bookings=('is_canceled','count'),
    canceled_bookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
deposit_analysis['cancellation_rate']*=100
print(deposit_analysis.round(2).to_string())
print("\nAnalysis completed")

#customer type analysis
print("\nCustomer type analysis")
customer_analysis=df_cleaned.groupby('customer_type').agg(
    total_bookings=('is_canceled','count'),
    canceled_boookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
customer_analysis['cancellation_rate']*=100
print(customer_analysis.round(2).to_string())
print("\nAnalysis completed")

#Distrubution channel analysis
print("\nDistribution channel analysis")
channel_analysis=df_cleaned.groupby('distribution_channel').agg(
    total_bookings=('is_canceled','count'),
    canceled_bookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
channel_analysis['cancellation_rate']*=100
print(channel_analysis.round(2).to_string())
print("\nAnalysis completed")

#ADR analysis
print("nADR analysis")
print("\nOverall ADR Statistics:")
print(df_cleaned['adr'].describe().round(2).to_string())
print("\nADR by cancellation status:")
adr_analysis=df_cleaned.groupby('is_canceled')['adr'].agg(
    ['count','mean','median','min','max']
)
adr_analysis.index=['Not canceled','canceled']
print(adr_analysis.round(2).to_string())
print("\nADR by hotel type:")
hotel_adr=df_cleaned.groupby('hotel')['adr'].agg(
['count','mean','median']
)
print(hotel_adr.round(2).to_string())
print("\nAnalysis completed")

#stay duration analysis
print("\nStay duration time")
df_cleaned['total_nights']=(
    df_cleaned['stays_in_weekend_nights']+
    df_cleaned['stays_in_week_nights']
)
bins=[-1,1,3,5,7,float('inf')]
labels=[
    '0-1 nights',
    '2-3 nights',
    '4-5 nights',
    '6-7 nights',
    'above 7 nights'
]
df_cleaned['stay_group']=pd.cut(
    df_cleaned['total_nights'],
    bins=bins,
    labels=labels
)
stay_analysis=df_cleaned.groupby(
    'stay_group',
    observed=False
).agg(
    total_bookings=('is_canceled','count'),
    canceled_bookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
stay_analysis['cancellation_rate']*100
print("\nStay Duration wise Cancellation Analysis:")
print(stay_analysis.round(2).to_string())
print("\nAverage Stay Duration by Hotel:")
hotel_stay=df_cleaned.groupby('hotel')['total_nights'].mean()
print(hotel_stay.round(2).to_string())
print("Analysis completed")

#special requests analysis
print("\nSpecial REquests analysis")
special_analysis=df_cleaned.groupby(
    'total_of_special_requests'
).agg(
    total_bookings=('is_canceled','count'),
    canceled_bookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
special_analysis['cancellation_rate']*=100
print("\nSpecial Requests wise Cancellation Analysis:")
print(special_analysis.round(2).to_string())
print("\nAnalysis completed")

#previous cancellations analysis
print("\n Previous cancellation analysis")
previous_analysis=df_cleaned.groupby('previous_cancellations').agg(
    total_bookings=('is_canceled','count'),
    canceled_bookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
previous_analysis['cancellation_rate']*=100
print("\nCancellation rate by previous cancellations:")
print(previous_analysis.round(2).to_string())
print("\nRepeat guest analysis")
repeat_analysis=df_cleaned.groupby('is_repeated_guest').agg(
    total_bookings=('is_canceled','count'),
    canceled_bookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
repeat_analysis['cancellation_rate']*=100
print("\nCancellation rate by Guest type:")
print(repeat_analysis.round(2).to_string())
print("\nAnalysis Completed")

#outlier analysis -ADR
print("\nADR outlier analysis")
Q1=df_cleaned['adr'].quantile(0.25)
Q3=df_cleaned['adr'].quantile(0.75)
IQR=Q3-Q1
lower_limit=Q1-1.5*IQR
upper_limit=Q3+1.5*IQR
outliers=df_cleaned[
    (df_cleaned['adr']<lower_limit)|
    (df_cleaned['adr']>upper_limit)
]
print("Q1:",round(Q1,2))
print("Q3:",round(Q3,2))
print("IQR:",round(IQR,2))
print("Lower Limit:",round(lower_limit,2))
print("upper limit:",round(upper_limit,2))
print("Number od ADR outliers:",len(outliers))
print("Percentage of ADR outliers:",
round(len(outliers)/len(df_cleaned)*100,2),"%")
print(df_cleaned['adr'].nsmallest(5).to_string(index=False))
print("\nHighest ADR values:")
print(df_cleaned['adr'].nlargest(5).to_string(index=False))
print("\nAnalysis completed")

#lead time,adults, total_nights analysis
print("Lead time, Adults, Total_nights Analysis")
columns=['lead_time','adults','total_nights']
for column in columns:
    print(f"\n{column.upper()} outlier analysis")
    Q1=df_cleaned[column].quantile(0.25)
    Q3=df_cleaned[column].quantile(0.75)
    IQR=Q3-Q1
    lower_limit=Q1-1.5*IQR
    upper_limit=Q3+1.5*IQR
    outliers=df_cleaned[
        (df_cleaned[column]<lower_limit)|
        (df_cleaned[column]>upper_limit)
    ]
    print("Q1:",round(Q1,2))
    print("Q3:",round(Q3,2))
    print("IQR:",round(IQR,2))
    print("Lower limit:",round(lower_limit,2))
    print("upper limit:",round(upper_limit,2))
    print("Number of Outliers:",len(outliers))
    percentage=len(outliers)/len(df_cleaned)*100
    print("Outlier Percentage:",round(percentage,2),"%")
print("\nAll outlier analysis completed")

# ============================================================
# TASK 1: COMPLETE PLOTLY DATA VISUALIZATION
# HOTEL BOOKING CANCELLATION & DEMAND DASHBOARD
# ============================================================

import os
import plotly.express as px

print("\n========== PLOTLY DATA VISUALIZATION ==========")

# Create folder to save graphs
os.makedirs("visualizations", exist_ok=True)

# 1. OVERALL BOOKING CANCELLATION DISTRIBUTION

cancel_data = df_cleaned['is_canceled'].value_counts().reset_index()
cancel_data.columns = ['Booking Status', 'Bookings']
cancel_data['Booking Status'] = cancel_data['Booking Status'].map({
    0: 'Not Canceled',
    1: 'Canceled'
})

fig1 = px.pie(
    cancel_data,
    names='Booking Status',
    values='Bookings',
    title='Overall Booking Cancellation Distribution',
    hole=0.4
)
fig1.update_traces(textinfo='label+percent+value')
fig1.write_html("visualizations/01_cancellation_distribution.html")


# 2. HOTEL-WISE CANCELLATION RATE

hotel_data = df_cleaned.groupby('hotel', as_index=False).agg(
    cancellation_rate=('is_canceled', 'mean')
)
hotel_data['cancellation_rate'] *= 100

fig2 = px.bar(
    hotel_data,
    x='hotel',
    y='cancellation_rate',
    text='cancellation_rate',
    title='Hotel-wise Cancellation Rate',
    labels={
        'hotel': 'Hotel Type',
        'cancellation_rate': 'Cancellation Rate (%)'
    }
)
fig2.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
fig2.write_html("visualizations/02_hotel_cancellation.html")


# 3. MONTH-WISE CANCELLATION RATE

month_order = [
    'January', 'February', 'March', 'April',
    'May', 'June', 'July', 'August',
    'September', 'October', 'November', 'December'
]

month_data = df_cleaned.groupby(
    'arrival_date_month', as_index=False
).agg(cancellation_rate=('is_canceled', 'mean'))

month_data['cancellation_rate'] *= 100
month_data['arrival_date_month'] = pd.Categorical(
    month_data['arrival_date_month'],
    categories=month_order,
    ordered=True
)
month_data = month_data.sort_values('arrival_date_month')

fig3 = px.line(
    month_data,
    x='arrival_date_month',
    y='cancellation_rate',
    markers=True,
    title='Monthly Booking Cancellation Trend',
    labels={
        'arrival_date_month': 'Arrival Month',
        'cancellation_rate': 'Cancellation Rate (%)'
    }
)
fig3.update_traces(text=month_data['cancellation_rate'].round(2),
                   mode='lines+markers+text',
                   textposition='top center')
fig3.write_html("visualizations/03_monthly_cancellation.html")


# 4. LEAD TIME CANCELLATION ANALYSIS

lead_bins = [-1, 7, 30, 90, 180, 365, float('inf')]
lead_labels = [
    '0-7 days', '8-30 days', '31-90 days',
    '91-180 days', '181-365 days', 'Above 365 days'
]

lead_data = df_cleaned.copy()
lead_data['lead_group'] = pd.cut(
    lead_data['lead_time'],
    bins=lead_bins,
    labels=lead_labels
)

lead_analysis = lead_data.groupby(
    'lead_group', observed=False, as_index=False
).agg(cancellation_rate=('is_canceled', 'mean'))

lead_analysis['cancellation_rate'] *= 100

fig4 = px.bar(
    lead_analysis,
    x='lead_group',
    y='cancellation_rate',
    text='cancellation_rate',
    title='Lead Time vs Cancellation Rate',
    labels={
        'lead_group': 'Booking Lead Time',
        'cancellation_rate': 'Cancellation Rate (%)'
    }
)
fig4.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
fig4.write_html("visualizations/04_lead_time_analysis.html")


# 5. MARKET SEGMENT CANCELLATION RATE

market_data = df_cleaned.groupby(
    'market_segment', as_index=False
).agg(cancellation_rate=('is_canceled', 'mean'))

market_data['cancellation_rate'] *= 100

fig5 = px.bar(
    market_data,
    x='market_segment',
    y='cancellation_rate',
    text='cancellation_rate',
    title='Market Segment-wise Cancellation Rate',
    labels={
        'market_segment': 'Market Segment',
        'cancellation_rate': 'Cancellation Rate (%)'
    }
)
fig5.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
fig5.update_layout(xaxis_tickangle=-30)
fig5.write_html("visualizations/05_market_segment.html")


# 6. DEPOSIT TYPE CANCELLATION RATE

deposit_data = df_cleaned.groupby(
    'deposit_type', as_index=False
).agg(cancellation_rate=('is_canceled', 'mean'))

deposit_data['cancellation_rate'] *= 100

fig6 = px.bar(
    deposit_data,
    x='deposit_type',
    y='cancellation_rate',
    text='cancellation_rate',
    title='Deposit Type vs Cancellation Rate',
    labels={
        'deposit_type': 'Deposit Type',
        'cancellation_rate': 'Cancellation Rate (%)'
    }
)
fig6.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
fig6.write_html("visualizations/06_deposit_analysis.html")


# 7. ADR DISTRIBUTION

fig7 = px.histogram(
    df_cleaned,
    x='adr',
    nbins=60,
    title='Average Daily Rate (ADR) Distribution',
    labels={'adr': 'Average Daily Rate'}
)
fig7.write_html("visualizations/07_adr_distribution.html")


# 8. SPECIAL REQUESTS VS CANCELLATION RATE

special_data = df_cleaned.groupby(
    'total_of_special_requests', as_index=False
).agg(cancellation_rate=('is_canceled', 'mean'))

special_data['cancellation_rate'] *= 100

fig8 = px.bar(
    special_data,
    x='total_of_special_requests',
    y='cancellation_rate',
    text='cancellation_rate',
    title='Special Requests vs Cancellation Rate',
    labels={
        'total_of_special_requests': 'Number of Special Requests',
        'cancellation_rate': 'Cancellation Rate (%)'
    }
)
fig8.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
fig8.write_html("visualizations/08_special_requests.html")


print("\n========== VISUALIZATION SUMMARY ==========")
print("1. Overall Cancellation Distribution")
print("2. Hotel-wise Cancellation Rate")
print("3. Monthly Cancellation Trend")
print("4. Lead Time Analysis")
print("5. Market Segment Analysis")
print("6. Deposit Type Analysis")
print("7. ADR Distribution")
print("8. Special Requests Analysis")

print("\nAll 8 visualizations saved successfully!")
print("Folder: visualizations")
print("Open the HTML files in your browser to view the graphs.")

print("\n========== VISUALIZATION COMPLETED ==========")



# ============================================================
# TASK 2: CHI-SQUARE STATISTICAL ANALYSIS
# HOTEL BOOKING CANCELLATION & DEMAND DASHBOARD
# ============================================================

import pandas as pd
from scipy.stats import chi2_contingency

print("\n========== CHI-SQUARE TEST ANALYSIS ==========")

# Significance level
alpha = 0.05

# Categorical variables to test
categorical_columns = [
    'hotel',
    'market_segment',
    'deposit_type',
    'customer_type',
    'distribution_channel',
    'is_repeated_guest'
]

results = []

for column in categorical_columns:

    print(f"\n===== CHI-SQUARE TEST: {column.upper()} =====")

    # Create contingency table
    contingency_table = pd.crosstab(
        df_cleaned[column],
        df_cleaned['is_canceled']
    )

    # Perform Chi-Square test
    chi2, p_value, dof, expected = chi2_contingency(
        contingency_table
    )

    # Display results
    print("Chi-Square Statistic:", round(chi2, 4))
    print("Degrees of Freedom:", dof)
    print("P-Value:", p_value)

    # Hypothesis decision
    if p_value < alpha:
        decision = "Significant Association"
        print("Result: Reject the Null Hypothesis")
    else:
        decision = "No Significant Association"
        print("Result: Fail to Reject the Null Hypothesis")

    results.append({
        'Variable': column,
        'Chi_Square': chi2,
        'Degrees_of_Freedom': dof,
        'P_Value': p_value,
        'Decision': decision
    })

# Combined results
results_df = pd.DataFrame(results)

print("\n========== COMBINED CHI-SQUARE RESULTS ==========")
print(results_df.round(4).to_string(index=False))

# Save results
# Save Chi-Square results
results_df.to_csv(
    "data/chi_square_results.csv",
    index=False
)

print("\nResults saved to data/chi_square_results.csv")
print("\n========== CHI-SQUARE ANALYSIS COMPLETED ==========")


# ============================================================
# TASK 3: LOGISTIC REGRESSION MODEL
# HOTEL BOOKING CANCELLATION PREDICTION
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

print("\n========== LOGISTIC REGRESSION MODEL ==========")

# 1. Prepare features and target

data = df_cleaned.copy()

# Remove columns that directly reveal the final booking outcome
# and columns that are not suitable as prediction features.
drop_columns = [
    'is_canceled',
    'reservation_status',
    'reservation_status_date',
    'total_nights',
    'stay_group'
]

X = data.drop(
    columns=[col for col in drop_columns if col in data.columns]
)

y = data['is_canceled']

# 2. Identify numerical and categorical columns

categorical_columns = X.select_dtypes(
    include=['object', 'category']
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=['number']
).columns.tolist()

print("\nNumber of Features:", X.shape[1])
print("Numerical Features:", len(numerical_columns))
print("Categorical Features:", len(categorical_columns))

# 3. Preprocessing

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_columns),
        ('cat', categorical_transformer, categorical_columns)
    ]
)

# 4. Create model pipeline

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(
        max_iter=1000,
        class_weight='balanced',
        random_state=42
    ))
])

# 5. Split dataset into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# 6. Train model

print("\nTraining Logistic Regression Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")

# 7. Predictions

y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

# 8. Model evaluation

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_probability)

print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC Score:", round(roc_auc, 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 9. Save model

import joblib

joblib.dump(model, "data/hotel_cancellation_model.pkl")

print("\nModel saved as hotel_cancellation_model.pkl")

# 10. Save evaluation metrics

metrics_df = pd.DataFrame({
    'Metric': [
        'Accuracy',
        'Precision',
        'Recall',
        'F1 Score',
        'ROC-AUC'
    ],
    'Score': [
        accuracy,
        precision,
        recall,
        f1,
        roc_auc
    ]
})

metrics_df.to_csv(
    "data/model_evaluation_results.csv",
print("\nModel evaluation saved to model_evaluation_results.csv")
)

print("\n========== LOGISTIC REGRESSION COMPLETED ==========")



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

    try:
        probability = model.predict_proba(input_data)[0][1]

        st.metric(
            "Estimated Cancellation Probability",
            f"{probability * 100:.2f}%"
        )

        st.caption(
            "This is a model estimate based on the information entered, "
            "not a guarantee of the booking outcome."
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



