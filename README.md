# Hotel Booking Cancellation & Demand Analysis Dashboard

## 1. Project Overview
This project analyzes hotel booking data to understand booking cancellation patterns and demand trends. It uses data analysis and machine learning to identify factors associated with cancellations and estimate cancellation risk for individual bookings.

## 2. Objectives
- Analyze hotel booking cancellation patterns.
- Study the impact of lead time, deposit type, hotel type, and market segment.
- Perform Exploratory Data Analysis (EDA).
- Apply Chi-Square tests to identify associations.
- Build a Logistic Regression model to predict cancellation risk.
- Develop an interactive dashboard using Streamlit.

## 3. Technologies Used
- Python
- Pandas and NumPy
- Matplotlib, Seaborn and Plotly
- Scikit-learn
- SciPy
- Streamlit
- Joblib

## 4. Project Features
- Data cleaning and preprocessing.
- Exploratory data analysis and visualizations.
- Chi-Square statistical analysis.
- Logistic Regression cancellation prediction.
- Model evaluation.
- Interactive dashboard for exploring booking trends and estimating cancellation probability.



## 5. Project Structure

```text
IDS/
|-- data/
|   |-- hotel_bookings.csv
|   |-- hotel_bookings_cleaned.csv
|   |-- chi_square_results.csv
|   |-- model_evaluation_results.csv
|   `-- hotel_cancellation_model.pkl
|-- src/
|   `-- main.py
|-- notebooks/
|-- docs/
|-- images/
|-- visualizations/
|-- app.py
|-- requirements.txt
|-- README.md
`-- .gitignore
```

## 6. Installation and Execution

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run the dashboard
```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to view the dashboard.

## 7. Machine Learning
The project uses Logistic Regression to estimate the probability of hotel booking cancellation. Model performance is evaluated using accuracy, precision, recall, F1-score and ROC-AUC.

## 8. Limitations
- Predictions depend on the quality and features of the available dataset.
- The model's estimates are not guaranteed outcomes.
- Further model comparisons and improvements can be explored.

## 9. Future Scope
- Compare additional machine learning algorithms.
- Improve prediction performance.
- Add model explainability techniques.
- Deploy the dashboard online.

## 10. Dataset
The project uses a hotel booking dataset. Please retain the original dataset source and attribution when sharing the project.
