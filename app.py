from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle, numpy as np, json

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

with open('/home/claude/ml_project/models.pkl', 'rb') as f:
    data = pickle.load(f)

models  = data['models']
scaler  = data['scaler']
le_dept = data['le_dept']
le_edu  = data['le_edu']
features = data['features']

class EmployeeInput(BaseModel):
    age: float
    experience: float
    department: str
    education: str
    training_hours: float
    job_satisfaction: float
    projects_completed: float
    overtime_hours: float
    salary_band: float
    team_size: float
    absent_days: float
    model_name: str = "SVR"

@app.post("/predict")
def predict(emp: EmployeeInput):
    dept_enc = int(le_dept.transform([emp.department])[0])
    edu_enc  = int(le_edu.transform([emp.education])[0])
    X = np.array([[emp.age, emp.experience, emp.training_hours,
                   emp.job_satisfaction, emp.projects_completed,
                   emp.overtime_hours, emp.salary_band, emp.team_size,
                   emp.absent_days, dept_enc, edu_enc]])
    X_s = scaler.transform(X)
    model = models[emp.model_name]
    pred  = float(model.predict(X_s)[0])
    return {"prediction": round(pred, 2), "model": emp.model_name}

@app.get("/metrics")
def metrics():
    with open('/home/claude/ml_project/metrics.json') as f:
        return json.load(f)

@app.get("/eda")
def eda():
    with open('/home/claude/ml_project/eda.json') as f:
        return json.load(f)
