"""FastAPI application entrypoint for CardioXAI."""

from contextlib import asynccontextmanager
from datetime import datetime
import importlib
from typing import Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
from sqlalchemy import desc, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
import uvicorn

from config import CORS_ORIGINS, DATABASE_URL, HOST, PORT
from database import Report, User, get_db, init_db
from schemas import ClinicalFeaturesInput, LoginRequest, RegisterRequest, UpdateProfileRequest
from services.auth_service import (
    create_access_token,
    get_current_user,
    get_optional_user,
    hash_password,
    serialize_user,
    verify_password,
)
from services.ml_service import build_shap_chart, feature_order, metadata, run_prediction
from services.pdf_service import generate_pdf_report

_rag_pipeline = None
_rag_error: Optional[str] = None


def _load_rag():
    global _rag_pipeline, _rag_error
    if _rag_pipeline is None:
        try:
            _rag_pipeline = importlib.import_module("rag_pipeline")
            _rag_error = None
        except Exception as exc:
            _rag_error = str(exc)
    return _rag_pipeline, _rag_error


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="CardioXAI API",
    version="2.1.0",
    description="Explainable AI Heart Disease Prediction API powered by FastAPI, Uvicorn, and SQLAlchemy.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Requested-With"],
    max_age=86400,
)


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    msg = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    return JSONResponse(status_code=exc.status_code, content={"error": msg, "detail": exc.detail})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = exc.errors()
    first = errors[0] if errors else {}
    loc = ".".join(str(x) for x in first.get("loc", []) if x != "body")
    msg = f"{loc}: {first.get('msg', 'Invalid request payload')}" if loc else first.get("msg", "Invalid request payload")
    return JSONResponse(status_code=422, content={"error": msg, "detail": errors})


# ──────────────────────────────────────────────
# Health
# ──────────────────────────────────────────────
@app.get("/api/health")
def health():
    db_backend = "sqlite" if DATABASE_URL.startswith("sqlite") else "postgresql"
    return {
        "status": "ok",
        "server": "FastAPI + Uvicorn",
        "database": db_backend,
        "model": "Logistic Regression",
        "dataset": "Cleveland Heart Disease (UCI)",
        "accuracy": round(metadata["lr_accuracy"] * 100, 1),
        "auc": round(metadata["lr_auc"], 4),
        "samples": metadata["n_samples"],
        "xai": "Real Linear SHAP",
    }


# ──────────────────────────────────────────────
# Auth Routes
# ──────────────────────────────────────────────
@app.post("/api/auth/register", status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, db: Session = Depends(get_db)):
    email = payload.email.lower().strip()
    user = User(
        email=email,
        password_hash=hash_password(payload.password),
        first_name=payload.firstName.strip(),
        last_name=payload.lastName.strip(),
        date_of_birth=payload.dateOfBirth,
        gender=payload.gender,
        phone=payload.phone,
        blood_group=payload.bloodGroup,
        medical_history=payload.medicalHistory,
    )
    db.add(user)
    try:
        db.commit()
        db.refresh(user)
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered") from exc

    token = create_access_token(user.id)
    return {"token": token, "user": serialize_user(user)}


@app.post("/api/auth/login")
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    email = payload.email.lower().strip()
    user = db.scalar(select(User).where(User.email == email))
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")

    token = create_access_token(user.id)
    return {"token": token, "user": serialize_user(user)}


@app.get("/api/auth/me")
def get_me(current_user: User = Depends(get_current_user)):
    return serialize_user(current_user, include_stats=True)


@app.put("/api/auth/update")
def update_profile(
    payload: UpdateProfileRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    field_map = {
        "firstName": "first_name",
        "lastName": "last_name",
        "phone": "phone",
        "bloodGroup": "blood_group",
        "medicalHistory": "medical_history",
        "dateOfBirth": "date_of_birth",
        "gender": "gender",
    }
    updates = payload.model_dump(exclude_none=True)
    for api_key, val in updates.items():
        setattr(current_user, field_map[api_key], val)
    db.commit()
    return {"message": "Profile updated"}


# ──────────────────────────────────────────────
# Prediction & Report Routes
# ──────────────────────────────────────────────
@app.post("/api/predict")
def predict(
    payload: ClinicalFeaturesInput,
    current_user: Optional[User] = Depends(get_optional_user),
    db: Session = Depends(get_db),
):
    input_dict = payload.to_feature_dict()
    prediction_out = run_prediction(input_dict)

    result = {
        "probability": prediction_out["probability"],
        "prediction": prediction_out["prediction"],
        "shap_chart": prediction_out["shap_chart"],
        "shap_values": prediction_out["shap_values"],
        "explanation": prediction_out["explanation"],
        "model_info": prediction_out["model_info"],
    }

    if current_user is not None:
        report = Report(
            user_id=current_user.id,
            input_data=input_dict,
            probability=prediction_out["probability"],
            prediction=prediction_out["prediction"],
            risk_level=prediction_out["risk_level"],
            shap_values=prediction_out["shap_values"],
            explanation=prediction_out["explanation"],
            patient_note=payload.patientNote,
        )
        current_user.report_count += 1
        db.add(report)
        db.commit()
        db.refresh(report)
        result["reportId"] = report.id

    return result


@app.post("/api/report/pdf")
def generate_report_pdf_endpoint(payload: ClinicalFeaturesInput):
    input_dict = payload.to_feature_dict()
    prediction_out = run_prediction(input_dict)
    pdf_b64 = generate_pdf_report(
        input_dict=input_dict,
        prob=prediction_out["probability"],
        explanation=prediction_out["explanation"],
        shap_chart_b64=prediction_out["shap_chart"],
        patient_info=payload.patientInfo,
    )
    return {
        "pdf": pdf_b64,
        "filename": f"heart_risk_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
    }


def _serialize_report_summary(report: Report) -> dict:
    return {
        "_id": report.id,
        "userId": report.user_id,
        "inputData": report.input_data,
        "probability": report.probability,
        "prediction": report.prediction,
        "riskLevel": report.risk_level,
        "explanation": report.explanation,
        "createdAt": report.created_at,
        "patientNote": report.patient_note,
    }


@app.get("/api/user/reports")
def get_user_reports(
    page: int = Query(1, ge=1),
    limit: int = Query(10, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    all_user_reports = db.scalars(
        select(Report)
        .where(Report.user_id == current_user.id)
        .order_by(desc(Report.created_at))
    ).all()
    total = len(all_user_reports)
    skip = (page - 1) * limit
    paged = all_user_reports[skip : skip + limit]
    return {
        "reports": [_serialize_report_summary(r) for r in paged],
        "total": total,
        "page": page,
        "pages": (total + limit - 1) // limit,
    }


@app.get("/api/user/reports/{report_id}")
def get_single_report(
    report_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    report = db.scalar(
        select(Report).where(Report.id == report_id, Report.user_id == current_user.id)
    )
    if not report:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found")

    data = _serialize_report_summary(report)
    data["shap_values"] = report.shap_values
    if report.shap_values:
        sv = np.array([s["impact"] for s in report.shap_values], dtype=float)
        data["shap_chart"] = build_shap_chart(sv, feature_order)
    return data


@app.get("/api/user/stats")
def get_user_stats(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    reports = db.scalars(
        select(Report)
        .where(Report.user_id == current_user.id)
        .order_by(Report.created_at)
    ).all()

    total = len(reports)
    if total == 0:
        return {"total": 0, "avgRisk": 0, "highRisk": 0, "lowRisk": 0, "trend": []}

    probs = [r.probability for r in reports]
    risk_counts = {"high": 0, "moderate": 0, "low": 0}
    for r in reports:
        risk_counts[r.risk_level or "low"] = risk_counts.get(r.risk_level or "low", 0) + 1

    trend = [
        {"date": r.created_at[:10], "probability": r.probability, "riskLevel": r.risk_level or "low"}
        for r in reports[-10:]
    ]
    return {
        "total": total,
        "avgRisk": round(sum(probs) / total * 100, 1),
        "highRisk": risk_counts["high"],
        "moderateRisk": risk_counts["moderate"],
        "lowRisk": risk_counts["low"],
        "trend": trend,
    }


# ──────────────────────────────────────────────
# RAG Report Extraction Routes
# ──────────────────────────────────────────────
@app.post("/api/rag/extract")
async def rag_extract(
    request: Request,
    files: Optional[list[UploadFile]] = File(default=None),
    file: Optional[UploadFile] = File(default=None),
):
    rp, rag_err = _load_rag()
    if rp is None:
        err_msg = f"RAG pipeline failed to load: {rag_err}" if rag_err else "RAG pipeline not available."
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=err_msg)

    uploaded: list[UploadFile] = []
    if files:
        uploaded.extend(f for f in files if f and f.filename)
    if file and file.filename:
        uploaded.append(file)

    if not uploaded:
        form = await request.form()
        for value in form.values():
            if hasattr(value, "filename") and value.filename:
                uploaded.append(value)

    if not uploaded:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files received. Make sure you are sending multipart/form-data with field name 'files' or 'file'.",
        )

    allowed = {"pdf", "docx", "doc"}
    for f in uploaded:
        ext = (f.filename or "").lower().rsplit(".", 1)[-1]
        if ext not in allowed:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file: '{f.filename}'. Only PDF/DOCX allowed.",
            )

    try:
        per_report = []
        merged_vals = {}
        merged_conf = {}
        patient_name = ""
        report_notes_parts = []

        for f in uploaded:
            file_bytes = await f.read()
            if len(file_bytes) > 20 * 1024 * 1024:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"File '{f.filename}' exceeds 20 MB limit.",
                )

            result = rp.process_medical_report(file_bytes, f.filename)
            per_report.append({
                "filename": f.filename,
                "extracted_values": result["extracted_values"],
                "confidence": result["confidence"],
                "text_preview": result["raw_text_preview"],
            })
            if result["patient_name"] and not patient_name:
                patient_name = result["patient_name"]
            if result["report_notes"]:
                report_notes_parts.append(f"[{f.filename}] {result['report_notes']}")

            for field, val in result["extracted_values"].items():
                new_conf = float(result["confidence"].get(field, 0.0))
                cur_conf = float(merged_conf.get(field, -1))
                if new_conf > cur_conf:
                    merged_vals[field] = val
                    merged_conf[field] = new_conf

        return {
            "success": True,
            "extracted_values": merged_vals,
            "confidence": merged_conf,
            "patient_name": patient_name,
            "report_notes": " | ".join(report_notes_parts),
            "per_report": per_report,
            "report_count": len(uploaded),
            "filenames": [f.filename for f in uploaded],
        }
    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=422, detail=str(ve)) from ve
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Extraction failed: {exc}") from exc


@app.get("/api/rag/health")
def rag_health():
    checks = {}
    for pkg, alias in [
        ("pdfplumber", "pdfplumber"),
        ("docx", "python_docx"),
        ("groq", "groq"),
    ]:
        try:
            __import__(pkg)
            checks[alias] = True
        except ImportError:
            checks[alias] = False

    all_ok = all(checks.values())
    payload = {
        "rag_available": bool(all_ok),
        "dependencies": checks,
        "model": "qwen/qwen3-32b (GroqCloud)",
        "retrieval": "TF-IDF + Cosine Similarity",
    }
    return JSONResponse(status_code=200 if all_ok else 503, content=payload)


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
