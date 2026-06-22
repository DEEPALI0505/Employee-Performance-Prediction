# Employee Performance Prediction

> Predict employee productivity scores using Machine Learning  
> Author: Deepali | B.E. CSE, Galgotias College of Engineering and Technology

## Overview

This project trains three ML models to predict employee productivity scores (0–100) from 11 workforce features. It includes exploratory data analysis, model comparison, and an interactive web app.

## Models

| Model | RMSE | MAE | R² |
|-------|------|-----|-----|
| Linear Regression | 5.15 | 4.19 | **0.909** |
| KNN (k=7) | 6.68 | 5.45 | 0.847 |
| SVR (RBF kernel) | 6.73 | 5.46 | 0.845 |

**Best model: Linear Regression** with R² = 0.909

## Features Used

| Feature | Type | Description |
|---------|------|-------------|
| Age | Numeric | Employee age (22–58) |
| Experience_Years | Numeric | Years of work experience |
| Training_Hours | Numeric | Annual training hours (0–100) |
| Job_Satisfaction | Numeric | Score 1–10 |
| Projects_Completed | Numeric | Number of projects |
| Overtime_Hours | Binary | 0 = No, 1 = Yes |
| Salary_Band | Ordinal | 1 (lowest) to 5 (highest) |
| Team_Size | Numeric | Number of team members |
| Absent_Days | Numeric | Days absent per year |
| Department | Categorical | Engineering/Finance/HR/Marketing/Operations/Sales |
| Education_Level | Categorical | Diploma/Bachelor/Master/PhD |

## Project Structure

```
employee-performance-prediction/
├── train_models.py       # Data generation + model training
├── streamlit_app.py      # Interactive Streamlit web app
├── app.py                # FastAPI REST backend
├── employee_data.csv     # Generated dataset (500 rows)
├── models.pkl            # Serialized trained models + scaler
├── metrics.json          # Evaluation metrics
├── eda.json              # EDA summary stats
└── README.md
```

## Setup & Run

```bash
# Install dependencies
pip install scikit-learn pandas numpy matplotlib seaborn streamlit fastapi uvicorn

# Train models
python train_models.py

# Run Streamlit app
streamlit run streamlit_app.py

# Or run FastAPI backend
uvicorn app:app --reload
```

## API Endpoints (FastAPI)

```
POST /predict   — predict productivity for an employee
GET  /metrics   — model evaluation metrics
GET  /eda       — EDA summary statistics
```

### Sample prediction request

```json
POST /predict
{
  "age": 32,
  "experience": 8,
  "department": "Engineering",
  "education": "Master",
  "training_hours": 40,
  "job_satisfaction": 7.5,
  "projects_completed": 10,
  "overtime_hours": 0,
  "salary_band": 3,
  "team_size": 8,
  "absent_days": 5,
  "model_name": "SVR"
}
```

## Key Findings

- Experience and Age are the strongest predictors (r ≈ 0.90+)
- Training hours and Job Satisfaction have moderate positive correlations
- Absent days negatively impact productivity
- HR department shows highest average productivity
- Linear Regression outperforms KNN and SVR on this dataset
