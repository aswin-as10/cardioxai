"""Pydantic v2 request and response validation schemas."""

from typing import Any, Optional
from pydantic import BaseModel, ConfigDict, EmailStr, Field


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1)
    firstName: str = Field(..., min_length=1, max_length=120)
    lastName: str = Field(..., min_length=1, max_length=120)
    dateOfBirth: str = ""
    gender: str = ""
    phone: str = ""
    bloodGroup: str = ""
    medicalHistory: str = ""


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1)


class UpdateProfileRequest(BaseModel):
    firstName: Optional[str] = Field(default=None, min_length=1, max_length=120)
    lastName: Optional[str] = Field(default=None, min_length=1, max_length=120)
    phone: Optional[str] = None
    bloodGroup: Optional[str] = None
    medicalHistory: Optional[str] = None
    dateOfBirth: Optional[str] = None
    gender: Optional[str] = None


class ClinicalFeaturesInput(BaseModel):
    """13 Cleveland heart disease clinical parameters with physiological bounds."""

    model_config = ConfigDict(extra="allow")

    age: float = Field(..., ge=1, le=120)
    sex: float = Field(..., ge=0, le=1)
    cp: float = Field(..., ge=0, le=4)
    trestbps: float = Field(..., ge=40, le=300)
    chol: float = Field(..., ge=50, le=800)
    fbs: float = Field(..., ge=0, le=1)
    restecg: float = Field(..., ge=0, le=2)
    thalach: float = Field(..., ge=30, le=250)
    exang: float = Field(..., ge=0, le=1)
    oldpeak: float = Field(..., ge=0, le=15)
    slope: float = Field(..., ge=0, le=3)
    ca: float = Field(..., ge=0, le=4)
    thal: float = Field(..., ge=0, le=7)
    patientNote: str = ""
    patientInfo: dict[str, Any] = Field(default_factory=dict)

    def to_feature_dict(self) -> dict[str, float]:
        return {
            "age": float(self.age),
            "sex": float(self.sex),
            "cp": float(self.cp),
            "trestbps": float(self.trestbps),
            "chol": float(self.chol),
            "fbs": float(self.fbs),
            "restecg": float(self.restecg),
            "thalach": float(self.thalach),
            "exang": float(self.exang),
            "oldpeak": float(self.oldpeak),
            "slope": float(self.slope),
            "ca": float(self.ca),
            "thal": float(self.thal),
        }
