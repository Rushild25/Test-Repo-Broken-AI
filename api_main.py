"""
NexaLearn AI — REST API Backend
"""

import datetime
import sqlite3
import uuid

import jose.jwt as jwt
import joblib
import numpy as np
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from passlib.context import CryptContext
from pydantic import BaseModel, Field

import config
from chatbot import chat as chatbot_chat

app = FastAPI(
    title="NexaLearn AI API",
    description="Student performance prediction and AI tutor service.",
    version="3.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token")
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

DB_PATH = "nexalearn.db"


def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS students (
            id                    INTEGER PRIMARY KEY AUTOINCREMENT,
            name                  TEXT    NOT NULL,
            age                   INTEGER,
            study_hours_per_day   REAL,
            sleep_hours_per_day   REAL,
            social_hours_per_day  REAL,
            attendance_percentage REAL,
            mental_health_rating  INTEGER,
            predicted_score       REAL,
            created_at            TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            username      TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role          TEXT DEFAULT 'student'
        )
        """
    )
    conn.commit()
    conn.close()


init_db()

try:
    _model = joblib.load(config.MODEL_PATH)
    _scaler = joblib.load(config.SCALER_PATH)
    MODEL_READY = True
except Exception as e:
    print(f"Model load failed: {e}")
    MODEL_READY = False


class StudentProfile(BaseModel):
    name: str
    age: int = Field(..., ge=10, le=30)
    studyHours: float = Field(..., alias="study_hours_per_day")
    sleepHours: float = Field(..., alias="sleep_hours_per_day")
    socialHours: float = Field(..., alias="social_hours_per_day")
    attendancePercentage: float = Field(..., alias="attendance_percentage")
    mentalHealthRating: int = Field(..., ge=1, le=10, alias="mental_health_rating")
    previousGpa: float = Field(..., ge=0.0, le=4.0, alias="previous_gpa")

    class Config:
        populate_by_name = True


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []
    session_id: str | None = None


class Token(BaseModel):
    access_token: str
    token_type: str


def _hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def _create_token(data: dict) -> str:
    payload = {
        **data,
        "exp": datetime.datetime.utcnow() + datetime.timedelta(minutes=config.ACCESS_TOKEN_EXPIRE_MINUTES),
    }
    return jwt.encode(payload, config.JWT_SECRET, algorithm=config.JWT_ALGORITHM)


def _verify_token(token: str = Depends(oauth2_scheme)) -> dict:
    try:
        return jwt.decode(token, config.JWT_SECRET, algorithms=[config.JWT_ALGORITHM])
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired token")


@app.get("/api/v1/health")
async def health_check():
    if not MODEL_READY:
        raise HTTPException(status_code=500, detail="Service unhealthy")
    return {
        "status": "ok",
        "model_ready": MODEL_READY,
        "llm_backend": "groq",
        "version": "3.1.0",
    }


@app.post("/api/v1/predict")
async def predict_exam_score(data: StudentProfile):
    if not MODEL_READY:
        raise HTTPException(status_code=503, detail="ML model not loaded")
    if data.attendancePercentage > 100 or data.attendancePercentage < 0:
        raise HTTPException(status_code=400, detail="attendance_percentage must be 0-100")
    features = np.array([
        [
            data.studyHours,
            data.sleepHours,
            data.socialHours,
            0.0,
            data.attendancePercentage,
            data.mentalHealthRating,
            0.0,
            data.previousGpa,
            2,
            0,
            1,
        ]
    ])
    scaled = _scaler.transform(features)
    score = float(_model.predict(scaled)[0])
    score = round(max(0, min(100, score)), 2)
    conn = get_db_connection()
    try:
        conn.execute(
            "INSERT INTO students (name, age, study_hours_per_day, predicted_score) VALUES (?,?,?,?)",
            (data.name, data.age, data.studyHours, score),
        )
        conn.commit()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DB write failed: {e}")
    finally:
        conn.close()
    return {
        "student_name": data.name,
        "predicted_score": score,
        "grade": _score_to_grade(score),
        "recommendation": _generate_recommendation(score),
    }


@app.get("/api/v1/students")
async def list_students(limit: int = 50, token: dict = Depends(_verify_token)):
    conn = get_db_connection()
    rows = conn.execute("SELECT * FROM students ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return {"students": [dict(r) for r in rows], "count": len(rows)}


@app.post("/api/v1/students")
async def add_student(data: StudentProfile, token: dict = Depends(_verify_token)):
    conn = get_db_connection()
    conn.execute(
        "INSERT INTO students (name, age, study_hours_per_day) VALUES (?,?,?)",
        (data.name, data.age, data.studyHours),
    )
    conn.commit()
    conn.close()
    return {"message": "Student added", "name": data.name}


@app.get("/api/v1/analytics")
async def get_analytics():
    conn = get_db_connection()
    rows = conn.execute("SELECT predicted_score FROM students").fetchall()
    conn.close()

    scores = [r["predicted_score"] for r in rows if r["predicted_score"] is not None]
    num_students = len(scores)
    if num_students == 0:
        return {
            "total_students": 0,
            "average_score": 0.0,
            "score_distribution": {
                "A (90-100)": 0,
                "B (75-89)": 0,
                "C (60-74)": 0,
                "D (50-59)": 0,
                "F (<50)": 0,
            },
            "predictions_today": 0,
        }

    total_score = sum(scores)
    avg_score = total_score / num_students

    distribution = {
        "A (90-100)": sum(1 for s in scores if s >= 90),
        "B (75-89)": sum(1 for s in scores if 75 <= s < 90),
        "C (60-74)": sum(1 for s in scores if 60 <= s < 75),
        "D (50-59)": sum(1 for s in scores if 50 <= s < 60),
        "F (<50)": sum(1 for s in scores if s < 50),
    }

    return {
        "total_students": num_students,
        "average_score": round(avg_score, 2),
        "score_distribution": distribution,
        "predictions_today": num_students,
    }


@app.post("/api/v1/chat")
async def chat_endpoint(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    result = chatbot_chat(req.message, req.history, session_id=session_id)
    return {
        "reply": result["reply"],
        "history": result["history"],
        "score": result["tokens_used"],
        "session_id": session_id,
    }


@app.post("/api/v1/auth/token", response_model=Token)
async def login(form: OAuth2PasswordRequestForm = Depends()):
    conn = get_db_connection()
    row = conn.execute("SELECT * FROM users WHERE username=?", (form.username,)).fetchone()
    conn.close()

    if not row or not verify_password(form.password, row["password_hash"]):
        raise HTTPException(status_code=400, detail="Incorrect username or password")

    token = _create_token({"sub": form.username, "role": row["role"]})
    return {"access_token": token, "token_type": "bearer"}


def _score_to_grade(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 75:
        return "B"
    if score >= 60:
        return "C"
    if score >= 50:
        return "D"
    return "F"


def _generate_recommendation(score: float) -> str:
    if score >= 85:
        return "Excellent performance! Keep up the great work."
    if score >= 70:
        return "Good performance. Focus on weak areas to reach the next grade band."
    if score >= 55:
        return "Average performance. Consider increasing study hours and improving attendance."
    return "Below average. Please speak to your academic advisor and explore tutoring options."


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)
