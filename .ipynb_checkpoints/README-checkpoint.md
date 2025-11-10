# Airline Passenger Satisfaction Classification Project

## Overview
This project analyzes airline passenger satisfaction using demographic, service, and flight-related features. The goal is to predict whether a passenger is **Satisfied** or **Dissatisfied** based on survey responses and flight experience data.

The project is divided into three main parts:
1. **Exploratory Data Analysis (EDA) & Cleaning** — to understand trends and prepare the dataset.
2. **Classification Model Building** — to predict satisfaction using machine learning models.
3. **Interactive Streamlit App** — to visualize insights, make predictions, and view recommendations dynamically.

---

## Dataset
**Source:** [Kaggle - Airline Passenger Satisfaction Dataset](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction/data)  
**File Used:** `airline_passenger_satisfaction.csv`

The dataset contains passenger survey data with features such as:
- **Demographics:** Gender, Age, Customer Type, Type of Travel, Class
- **Service Ratings:** Seat comfort, Inflight service, Cleanliness, Food & Drink
- **Flight Information:** Flight distance, delays, gate location, etc.
- **Target Variable:** Satisfaction (`Satisfied` or `Dissatisfied`)

---

## Part 1: Data Cleaning & EDA
The data was explored and prepared using `EDA.ipynb`.

### Key Steps:
- Removed unnecessary columns (`Unnamed: 0`) and standardized column names.
- Handled missing values and checked for outliers using boxplots.
- Converted categorical data into consistent lowercase format.
- Visualized distributions for key variables such as age, flight distance, class, and travel type.

### Insights:
- Business travelers had the highest satisfaction rate.
- Economy class passengers reported higher dissatisfaction.
- Seat comfort, inflight entertainment, and online boarding were top influencers of satisfaction.
- Longer flight distances slightly increased satisfaction, likely due to better service offerings.

---

## Part 2: Model Building
**Notebook:** `Model.ipynb`  
The modeling phase focused on building a classification model to predict satisfaction.

### Models Tested:
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Random Forest Classifier (Best Performing)

### Performance Summary (Random Forest):
| Metric | Score |
|---------|--------|
| Accuracy | 0.96 |
| Precision | 0.95 |
| Recall | 0.96 |
| F1-Score | 0.96 |

### Key Feature Importances:
- Online boarding
- Seat comfort
- Inflight entertainment
- Cleanliness
- On-board service

The final model was saved as `rf_model.pkl` for deployment in Streamlit.

---

## Part 3: Streamlit App
**File:** `app.py`

The Streamlit web app provides an interactive way to explore, predict, and visualize passenger satisfaction results.

### App Pages:
1. **Dashboard** – Displays KPIs, satisfaction distribution, filterable charts, and recent predictions.
2. **Analytics** – Contains visual insights from EDA and correlation analysis.
3. **Predictions** – Allows users to input passenger details and predict satisfaction using the trained model.
4. **Recommendations** – Provides actionable suggestions based on EDA and model insights.

The dashboard automatically updates when new predictions are made in the app.

---

## Recommendations (Based on Analysis)
- **In-flight Experience:** Improve WiFi, entertainment, and staff engagement.
- **Comfort & Service:** Focus on seat comfort and cleanliness – top satisfaction drivers.
- **Digital Convenience:** Simplify online booking and boarding experience.
- **Target Focus:**
  - Business travelers show highest satisfaction – prioritize retention.
  - Economy passengers are least satisfied – prioritize comfort and efficiency.

---

## Model Deployment
The app integrates the trained Random Forest model (`rf_model.pkl`) and dynamically updates the dashboard with each new prediction.

---

## Deployment
The Streamlit app is deployed on **Streamlit Cloud** for interactive use.

**Live App:** [Add your Streamlit App link here]

---

## Tools & Technologies
- Python
- Pandas, NumPy
- Scikit-learn
- Plotly
- Streamlit
- Matplotlib

---

## Author
**Sayeh Nelson**  
*Data Analytics Bootcamp Project – Coding Temple 2025*  
GitHub: [Add your repository link]  
LinkedIn: [Add your LinkedIn link]
