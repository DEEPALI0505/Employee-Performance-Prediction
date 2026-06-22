"""
Employee Performance Prediction — Model Training Script
Author: Deepali
Models: Linear Regression, KNN, SVR
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle, json, os

np.random.seed(42)
n = 500

departments = ['Engineering', 'Marketing', 'Sales', 'HR', 'Finance', 'Operations']
education   = ['Bachelor', 'Master', 'PhD', 'Diploma']

dept    = np.random.choice(departments, n)
edu     = np.random.choice(education, n)
age     = np.random.randint(22, 58, n)
exp     = np.clip(age - 22 + np.random.randint(-3, 4, n), 0, 35)
train_h = np.random.randint(0, 100, n)
sat     = np.random.uniform(1, 10, n)
proj    = np.random.randint(1, 20, n)
ot      = np.random.choice([0, 1], n, p=[0.6, 0.4])
sal_band= np.random.randint(1, 6, n)
team    = np.random.randint(3, 20, n)
absent  = np.random.randint(0, 30, n)

dept_s = {'Engineering':5,'Finance':4,'Operations':3,'Marketing':3,'Sales':2,'HR':2}
edu_s  = {'PhD':5,'Master':4,'Bachelor':3,'Diploma':2}

productivity = (
    0.15*exp + 0.12*sat + 0.08*(train_h/10) + 0.10*(proj/2)
    + 0.08*sal_band + 0.06*ot - 0.10*(absent/5)
    + np.array([dept_s[d] for d in dept])*0.04
    + np.array([edu_s[e]  for e in edu])*0.03
    + np.random.normal(0, 0.5, n)
)
productivity = np.clip(productivity * 10, 20, 100).round(2)

df = pd.DataFrame({
    'Age': age, 'Experience_Years': exp, 'Department': dept,
    'Education_Level': edu, 'Training_Hours': train_h,
    'Job_Satisfaction': sat.round(2), 'Projects_Completed': proj,
    'Overtime_Hours': ot, 'Salary_Band': sal_band,
    'Team_Size': team, 'Absent_Days': absent,
    'Productivity_Score': productivity
})
df.to_csv('employee_data.csv', index=False)
print(f"Dataset saved: {len(df)} rows, {df.shape[1]} columns")

le_dept = LabelEncoder(); le_edu = LabelEncoder()
df['Dept_Enc'] = le_dept.fit_transform(df['Department'])
df['Edu_Enc']  = le_edu.fit_transform(df['Education_Level'])

features = ['Age','Experience_Years','Training_Hours','Job_Satisfaction',
            'Projects_Completed','Overtime_Hours','Salary_Band','Team_Size',
            'Absent_Days','Dept_Enc','Edu_Enc']
X, y = df[features], df['Productivity_Score']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
Xtr = scaler.fit_transform(X_train)
Xte = scaler.transform(X_test)

models_cfg = {
    'Linear Regression': LinearRegression(),
    'KNN':               KNeighborsRegressor(n_neighbors=7),
    'SVR':               SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1)
}

print("\n" + "="*50)
results = {}
trained = {}
for name, m in models_cfg.items():
    m.fit(Xtr, y_train)
    p = m.predict(Xte)
    rmse = float(np.sqrt(mean_squared_error(y_test, p)))
    mae  = float(mean_absolute_error(y_test, p))
    r2   = float(r2_score(y_test, p))
    results[name] = {'RMSE': round(rmse,4), 'MAE': round(mae,4), 'R2': round(r2,4)}
    trained[name] = m
    print(f"{name:20s} | RMSE={rmse:.4f} | MAE={mae:.4f} | R²={r2:.4f}")

print("="*50)
best = max(results, key=lambda k: results[k]['R2'])
print(f"\nBest model: {best} (R²={results[best]['R2']})")

with open('models.pkl', 'wb') as f:
    pickle.dump({'models': trained, 'scaler': scaler,
                 'le_dept': le_dept, 'le_edu': le_edu,
                 'features': features}, f)
with open('metrics.json', 'w') as f:
    json.dump(results, f, indent=2)
print("\nSaved: models.pkl, metrics.json, employee_data.csv")
