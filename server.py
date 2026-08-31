from dotenv import load_dotenv
from pathlib import Path
ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

import os
import io
import csv
import zipfile
import logging
from datetime import datetime, timezone, timedelta
from typing import List, Optional, Literal

import bcrypt
import jwt
from bson import ObjectId
from fastapi import FastAPI, APIRouter, HTTPException, Request, Response, Depends
from fastapi.responses import StreamingResponse
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
from pydantic import BaseModel, Field, EmailStr


# ---------------- MongoDB ----------------
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# ---------------- App ----------------
app = FastAPI()
api_router = APIRouter(prefix="/api")

JWT_ALGORITHM = "HS256"

# ---------------- Auth helpers ----------------
def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

def verify_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))

def get_jwt_secret() -> str:
    return os.environ["JWT_SECRET"]

def create_access_token(user_id: str, email: str) -> str:
    payload = {
        "sub": user_id, "email": email,
        "exp": datetime.now(timezone.utc) + timedelta(hours=8),
        "type": "access",
    }
    return jwt.encode(payload, get_jwt_secret(), algorithm=JWT_ALGORITHM)

async def get_current_user(request: Request) -> dict:
    token = request.cookies.get("access_token")
    if not token:
        auth = request.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            token = auth[7:]
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        payload = jwt.decode(token, get_jwt_secret(), algorithms=[JWT_ALGORITHM])
        if payload.get("type") != "access":
            raise HTTPException(status_code=401, detail="Invalid token type")
        user = await db.users.find_one({"_id": ObjectId(payload["sub"])})
        if not user:
            raise HTTPException(status_code=401, detail="User not found")
        user["_id"] = str(user["_id"])
        user.pop("password_hash", None)
        return user
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")


async def require_admin(user: dict = Depends(get_current_user)) -> dict:
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin role required")
    return user


async def _audit(user: dict, action: str, entity_type: str, *,
                 entity_id: Optional[str] = None, study_id: Optional[str] = None,
                 summary: str = ""):
    try:
        await db.audit_logs.insert_one({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_email": user.get("email", ""),
            "user_role": user.get("role", ""),
            "action": action,
            "entity_type": entity_type,
            "entity_id": entity_id,
            "study_id": study_id,
            "summary": summary,
        })
    except Exception as e:
        logger.error(f"audit log failed: {e}")


# ---------------- Pydantic models ----------------
class LoginInput(BaseModel):
    email: EmailStr
    password: str

class PatientCreate(BaseModel):
    study_id: str = Field(..., min_length=1, max_length=50)
    patient_name: Optional[str] = ""
    age: int = Field(..., ge=18, le=120)
    gender: Literal["M", "F", "Other"]
    admission_time: str
    admission_diagnosis: Optional[str] = ""
    comorbidities: List[str] = []
    icu_bed_number: Optional[str] = None
    cr_number: Optional[str] = None

class PatientUpdate(BaseModel):
    patient_name: Optional[str] = None
    age: Optional[int] = Field(None, ge=18, le=120)
    gender: Optional[Literal["M", "F", "Other"]] = None
    admission_time: Optional[str] = None
    admission_diagnosis: Optional[str] = None
    comorbidities: Optional[List[str]] = None
    icu_bed_number: Optional[str] = None
    cr_number: Optional[str] = None

class HourlyLogCreate(BaseModel):
    log_time: str
    heart_rate: Optional[float] = Field(None, ge=0, le=300)
    systolic_bp: Optional[float] = Field(None, ge=0, le=300)
    diastolic_bp: Optional[float] = Field(None, ge=0, le=200)
    map: Optional[float] = Field(None, ge=0, le=250)
    resp_rate: Optional[float] = Field(None, ge=0, le=80)
    temp_f: Optional[float] = Field(None, ge=68, le=113)
    spo2: Optional[float] = Field(None, ge=0, le=100)
    gcs: Optional[int] = Field(None, ge=3, le=15)
    mech_vent: bool = False
    on_o2_supplement: bool = False
    vent_mode: Optional[str] = None
    fio2: Optional[float] = Field(None, ge=21, le=100)
    peep: Optional[float] = Field(None, ge=0, le=30)
    p_peak: Optional[float] = Field(None, ge=0, le=60)
    urine_output_ml_hr: Optional[float] = Field(None, ge=0, le=2000)
    intake_fluid_ml_hr: Optional[float] = Field(None, ge=0, le=2000)
    intake_feed_ml_hr: Optional[float] = Field(None, ge=0, le=2000)
    other_notes: Optional[str] = ""
    # Vasopressors / inotropes
    vaso_ne_dose: Optional[float] = Field(None, ge=0, le=10)
    vaso_adr_dose: Optional[float] = Field(None, ge=0, le=10)
    vaso_vasopressin_dose: Optional[float] = Field(None, ge=0, le=10)
    vaso_dopamine_dose: Optional[float] = Field(None, ge=0, le=50)
    vaso_dobutamine_dose: Optional[float] = Field(None, ge=0, le=50)

class DailyLabCreate(BaseModel):
    study_day: int = Field(..., ge=1, le=365)
    lab_time: str  # ISO datetime
    # Immunosepsis biomarkers & CBC
    procalcitonin: Optional[float] = Field(None, ge=0, le=100)         # ng/mL
    c_reactive_protein: Optional[float] = Field(None, ge=0, le=500)    # mg/L
    wbc: Optional[float] = Field(None, ge=0, le=200)                    # x10^9/L
    neutrophil_count: Optional[float] = Field(None, ge=0, le=200)       # x10^9/L
    lymphocyte_count: Optional[float] = Field(None, ge=0, le=50)        # x10^9/L
    platelets: Optional[float] = Field(None, ge=0, le=2000)             # x10^9/L
    # Metabolic & Organ Labs
    creatinine: Optional[float] = Field(None, ge=0, le=20)
    bun: Optional[float] = Field(None, ge=0, le=300)                    # Blood Urea Nitrogen mg/dL
    bilirubin: Optional[float] = Field(None, ge=0, le=60)               # Bilirubin Total mg/dL
    albumin: Optional[float] = Field(None, ge=0, le=10)                 # g/dL
    sodium: Optional[float] = Field(None, ge=100, le=200)               # mmol/L
    potassium: Optional[float] = Field(None, ge=1, le=10)               # mmol/L
    chloride: Optional[float] = Field(None, ge=60, le=180)              # mmol/L
    total_co2: Optional[float] = Field(None, ge=0, le=50)               # mmol/L
    lactate: Optional[float] = Field(None, ge=0, le=30)
    hemoglobin: Optional[float] = Field(None, ge=0, le=25)              # g/dL
    inr: Optional[float] = Field(None, ge=0, le=20)                     # International Normalized Ratio
    # ABG
    ph: Optional[float] = Field(None, ge=6.5, le=8)
    pao2: Optional[float] = Field(None, ge=0, le=600)
    paco2: Optional[float] = Field(None, ge=0, le=200)
    hco3: Optional[float] = Field(None, ge=0, le=60)
    # Infection workup
    infection_identified: Optional[bool] = None
    infection_source: Optional[str] = None
    infection_test: Optional[str] = None

class PocusCreate(BaseModel):
    study_day: int = Field(..., ge=1, le=365)
    pocus_datetime: str
    lung_findings: Optional[str] = ""   # FREE TEXT
    ivc_diameter_max_cm: Optional[float] = Field(None, ge=0, le=5)
    ivc_collapsibility_index: Optional[float] = Field(None, ge=0, le=100)
    lvef_estimate: Optional[str] = None
    rv_strain: bool = False

class OutcomesUpsert(BaseModel):
    antibiotics_started_time: Optional[str] = None
    sepsis_onset_time: Optional[str] = None
    final_diagnosis: Optional[str] = None
    icu_days_stay: Optional[int] = Field(None, ge=0, le=365)
    icu_outcome: Optional[Literal["Death", "Recovered","Transferred","LAMA"]] = None
    recovered_ward: Optional[str] = None


class AntibioticCreate(BaseModel):
    drug_name: str = Field(..., min_length=1, max_length=120)
    indication_type: Literal["Empirical", "Culture-Guided"]
    start_datetime: str
    dose_and_route: Optional[str] = ""
    frequency: Optional[Literal["OD", "BD", "TDS", "QID", "Continuous"]] = None

class AntibioticModify(BaseModel):
    change_datetime: str
    reason_for_change: Literal["Escalation", "De-escalation", "Adverse Event", "Organ Function Adjustment"]
    new_drug_name: Optional[str] = None
    new_dose_and_route: Optional[str] = None
    new_frequency: Optional[Literal["OD", "BD", "TDS", "QID", "Continuous"]] = None
    new_indication_type: Optional[Literal["Empirical", "Culture-Guided"]] = None
    notes: Optional[str] = None

class AntibioticStop(BaseModel):
    stop_datetime: str
    stop_reason: Optional[str] = None


def _prepare_hourly_doc(input: HourlyLogCreate, study_id: str) -> dict:
    doc = input.model_dump()
    if doc.get("map") is None and doc.get("systolic_bp") is not None and doc.get("diastolic_bp") is not None:
        doc["map"] = round((2 * doc["diastolic_bp"] + doc["systolic_bp"]) / 3, 1)
    doc["study_id"] = study_id
    return doc


# ---------------- Serializer ----------------
def serialize(doc: dict) -> dict:
    if not doc:
        return doc
    doc = dict(doc)
    if "_id" in doc:
        doc["id"] = str(doc.pop("_id"))
    return doc


# ---------------- Auth routes ----------------
@api_router.post("/auth/login")
async def login(input: LoginInput, response: Response):
    email = input.email.lower()
    user = await db.users.find_one({"email": email})
    if not user or not verify_password(input.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    token = create_access_token(str(user["_id"]), email)
    response.set_cookie(
        key="access_token", value=token, httponly=True,
        secure=False, samesite="lax", max_age=28800, path="/"
    )
    return {
        "id": str(user["_id"]),
        "email": email,
        "name": user.get("name", ""),
        "role": user.get("role", "researcher"),
        "access_token": token,
    }

@api_router.post("/auth/logout")
async def logout(response: Response):
    response.delete_cookie("access_token", path="/")
    return {"ok": True}

@api_router.get("/auth/me")
async def me(user: dict = Depends(get_current_user)):
    return user


# ---------------- Patient routes ----------------
@api_router.get("/patients")
async def list_patients(user: dict = Depends(get_current_user)):
    docs = await db.patients.find({}).sort("created_at", -1).to_list(1000)
    outcomes = await db.outcomes.find({}).to_list(10000)
    om = {o["study_id"]: o for o in outcomes}
    out = []
    for d in docs:
        s = serialize(d)
        o = om.get(s.get("study_id"))
        s["icu_outcome"] = o.get("icu_outcome") if o else None
        s["icu_days_stay"] = o.get("icu_days_stay") if o else None
        s["recovered_ward"] = o.get("recovered_ward") if o else None
        out.append(s)
    return out

@api_router.post("/patients")
async def create_patient(input: PatientCreate, user: dict = Depends(get_current_user)):
    existing = await db.patients.find_one({"study_id": input.study_id})
    if existing:
        raise HTTPException(status_code=409, detail="Study_ID already exists")
    doc = input.model_dump()
    now = datetime.now(timezone.utc).isoformat()
    doc["created_at"] = now
    doc["updated_at"] = now
    result = await db.patients.insert_one(doc)
    doc["_id"] = result.inserted_id
    await _audit(user, "create", "patient", entity_id=str(result.inserted_id),
                 study_id=input.study_id, summary=f"Enrolled {input.patient_name or input.study_id}")
    return serialize(doc)

@api_router.get("/patients/{study_id}")
async def get_patient(study_id: str, user: dict = Depends(get_current_user)):
    doc = await db.patients.find_one({"study_id": study_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Patient not found")
    return serialize(doc)

@api_router.put("/patients/{study_id}")
async def update_patient(study_id: str, input: PatientUpdate, user: dict = Depends(get_current_user)):
    updates = {k: v for k, v in input.model_dump().items() if v is not None}
    if not updates:
        raise HTTPException(status_code=400, detail="No updates provided")
    updates["updated_at"] = datetime.now(timezone.utc).isoformat()
    result = await db.patients.update_one({"study_id": study_id}, {"$set": updates})
    if result.matched_count == 0:
        raise HTTPException(status_code=404, detail="Patient not found")
    doc = await db.patients.find_one({"study_id": study_id})
    return serialize(doc)

@api_router.delete("/patients/{study_id}")
async def delete_patient(study_id: str, user: dict = Depends(get_current_user)):
    res = await db.patients.delete_one({"study_id": study_id})
    if res.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Patient not found")
    await db.hourly_logs.delete_many({"study_id": study_id})
    await db.daily_assessments.delete_many({"study_id": study_id})
    await db.pocus_entries.delete_many({"study_id": study_id})
    await db.outcomes.delete_many({"study_id": study_id})
    await db.antibiotics.delete_many({"study_id": study_id})
    await _audit(user, "delete", "patient", study_id=study_id,
                 summary=f"Deleted patient and all linked records")
    return {"ok": True}


# ---------------- Hourly logs ----------------
@api_router.get("/patients/{study_id}/hourly")
async def list_hourly(study_id: str, user: dict = Depends(get_current_user)):
    docs = await db.hourly_logs.find({"study_id": study_id}).sort("log_time", 1).to_list(5000)
    return [serialize(d) for d in docs]

@api_router.post("/patients/{study_id}/hourly")
async def create_hourly(study_id: str, input: HourlyLogCreate, user: dict = Depends(get_current_user)):
    patient = await db.patients.find_one({"study_id": study_id})
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    doc = _prepare_hourly_doc(input, study_id)
    doc["created_at"] = datetime.now(timezone.utc).isoformat()
    res = await db.hourly_logs.insert_one(doc)
    doc["_id"] = res.inserted_id
    return serialize(doc)

@api_router.put("/hourly/{log_id}")
async def update_hourly(log_id: str, input: HourlyLogCreate, user: dict = Depends(get_current_user)):
    existing = await db.hourly_logs.find_one({"_id": ObjectId(log_id)})
    if not existing:
        raise HTTPException(status_code=404, detail="Log not found")
    doc = _prepare_hourly_doc(input, existing["study_id"])
    doc["updated_at"] = datetime.now(timezone.utc).isoformat()
    await db.hourly_logs.update_one({"_id": ObjectId(log_id)}, {"$set": doc})
    updated = await db.hourly_logs.find_one({"_id": ObjectId(log_id)})
    await _audit(user, "update", "hourly_log", entity_id=log_id, study_id=existing["study_id"],
                 summary=f"Hourly log @ {input.log_time}")
    return serialize(updated)

@api_router.delete("/hourly/{log_id}")
async def delete_hourly(log_id: str, user: dict = Depends(get_current_user)):
    res = await db.hourly_logs.delete_one({"_id": ObjectId(log_id)})
    if res.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Log not found")
    return {"ok": True}


# ---------------- Daily lab assessments (now one-to-many per day) ----------------
@api_router.get("/patients/{study_id}/daily")
async def list_daily(study_id: str, user: dict = Depends(get_current_user)):
    docs = await db.daily_assessments.find({"study_id": study_id}).sort("lab_time", 1).to_list(5000)
    return [serialize(d) for d in docs]

@api_router.post("/patients/{study_id}/daily")
async def create_daily(study_id: str, input: DailyLabCreate, user: dict = Depends(get_current_user)):
    patient = await db.patients.find_one({"study_id": study_id})
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    doc = input.model_dump()
    doc["study_id"] = study_id
    doc["created_at"] = datetime.now(timezone.utc).isoformat()
    res = await db.daily_assessments.insert_one(doc)
    doc["_id"] = res.inserted_id
    await _audit(user, "create", "daily_lab", entity_id=str(res.inserted_id),
                 study_id=study_id, summary=f"Lab draw Day {input.study_day} @ {input.lab_time}")
    return serialize(doc)

@api_router.put("/daily/{lab_id}")
async def update_daily(lab_id: str, input: DailyLabCreate, user: dict = Depends(get_current_user)):
    existing = await db.daily_assessments.find_one({"_id": ObjectId(lab_id)})
    if not existing:
        raise HTTPException(status_code=404, detail="Lab not found")
    doc = input.model_dump()
    doc["study_id"] = existing["study_id"]
    doc["updated_at"] = datetime.now(timezone.utc).isoformat()
    await db.daily_assessments.update_one({"_id": ObjectId(lab_id)}, {"$set": doc})
    updated = await db.daily_assessments.find_one({"_id": ObjectId(lab_id)})
    await _audit(user, "update", "daily_lab", entity_id=lab_id, study_id=existing["study_id"],
                 summary=f"Lab draw Day {input.study_day} @ {input.lab_time}")
    return serialize(updated)

@api_router.delete("/daily/{lab_id}")
async def delete_daily(lab_id: str, user: dict = Depends(get_current_user)):
    res = await db.daily_assessments.delete_one({"_id": ObjectId(lab_id)})
    if res.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Lab not found")
    return {"ok": True}


# ---------------- POCUS ----------------
@api_router.get("/patients/{study_id}/pocus")
async def list_pocus(study_id: str, user: dict = Depends(get_current_user)):
    docs = await db.pocus_entries.find({"study_id": study_id}).sort("pocus_datetime", 1).to_list(2000)
    return [serialize(d) for d in docs]

@api_router.post("/patients/{study_id}/pocus")
async def create_pocus(study_id: str, input: PocusCreate, user: dict = Depends(get_current_user)):
    patient = await db.patients.find_one({"study_id": study_id})
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    doc = input.model_dump()
    doc["study_id"] = study_id
    doc["created_at"] = datetime.now(timezone.utc).isoformat()
    res = await db.pocus_entries.insert_one(doc)
    doc["_id"] = res.inserted_id
    return serialize(doc)

@api_router.put("/pocus/{pocus_id}")
async def update_pocus(pocus_id: str, input: PocusCreate, user: dict = Depends(get_current_user)):
    existing = await db.pocus_entries.find_one({"_id": ObjectId(pocus_id)})
    if not existing:
        raise HTTPException(status_code=404, detail="Pocus not found")
    doc = input.model_dump()
    doc["study_id"] = existing["study_id"]
    doc["updated_at"] = datetime.now(timezone.utc).isoformat()
    await db.pocus_entries.update_one({"_id": ObjectId(pocus_id)}, {"$set": doc})
    updated = await db.pocus_entries.find_one({"_id": ObjectId(pocus_id)})
    await _audit(user, "update", "pocus", entity_id=pocus_id, study_id=existing["study_id"],
                 summary=f"POCUS Day {input.study_day} @ {input.pocus_datetime}")
    return serialize(updated)

@api_router.delete("/pocus/{pocus_id}")
async def delete_pocus(pocus_id: str, user: dict = Depends(get_current_user)):
    res = await db.pocus_entries.delete_one({"_id": ObjectId(pocus_id)})
    if res.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Pocus not found")
    return {"ok": True}


# ---------------- Outcomes ----------------
@api_router.get("/patients/{study_id}/outcomes")
async def get_outcomes(study_id: str, user: dict = Depends(get_current_user)):
    doc = await db.outcomes.find_one({"study_id": study_id})
    return serialize(doc) if doc else None

@api_router.put("/patients/{study_id}/outcomes")
async def upsert_outcomes(study_id: str, input: OutcomesUpsert, user: dict = Depends(get_current_user)):
    patient = await db.patients.find_one({"study_id": study_id})
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    payload = input.model_dump()
    payload["study_id"] = study_id
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    await db.outcomes.update_one({"study_id": study_id}, {"$set": payload}, upsert=True)
    doc = await db.outcomes.find_one({"study_id": study_id})
    await _audit(user, "update", "outcomes", study_id=study_id,
                 summary=f"Outcome: {input.icu_outcome or '—'}; ward: {input.recovered_ward or '—'}")
    return serialize(doc)


# ---------------- Antibiotic Stewardship ----------------
@api_router.get("/patients/{study_id}/antibiotics")
async def list_antibiotics(study_id: str, user: dict = Depends(get_current_user)):
    docs = await db.antibiotics.find({"study_id": study_id}).sort("start_datetime", 1).to_list(2000)
    return [serialize(d) for d in docs]

@api_router.post("/patients/{study_id}/antibiotics")
async def create_antibiotic(study_id: str, input: AntibioticCreate, user: dict = Depends(get_current_user)):
    patient = await db.patients.find_one({"study_id": study_id})
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    doc = input.model_dump()
    doc["study_id"] = study_id
    doc["status"] = "Active"
    doc["stop_datetime"] = None
    doc["stop_reason"] = None
    doc["events"] = []
    doc["created_at"] = datetime.now(timezone.utc).isoformat()
    res = await db.antibiotics.insert_one(doc)
    doc["_id"] = res.inserted_id
    await _audit(user, "create", "antibiotic", entity_id=str(res.inserted_id),
                 study_id=study_id, summary=f"Started {input.drug_name} ({input.indication_type})")
    return serialize(doc)

@api_router.put("/antibiotics/{abx_id}")
async def update_antibiotic(abx_id: str, input: AntibioticCreate, user: dict = Depends(get_current_user)):
    existing = await db.antibiotics.find_one({"_id": ObjectId(abx_id)})
    if not existing:
        raise HTTPException(status_code=404, detail="Antibiotic not found")
    doc = input.model_dump()
    doc["updated_at"] = datetime.now(timezone.utc).isoformat()
    await db.antibiotics.update_one({"_id": ObjectId(abx_id)}, {"$set": doc})
    updated = await db.antibiotics.find_one({"_id": ObjectId(abx_id)})
    await _audit(user, "update", "antibiotic", entity_id=abx_id, study_id=existing["study_id"],
                 summary=f"Edited {input.drug_name} ({input.indication_type})")
    return serialize(updated)

@api_router.put("/antibiotics/{abx_id}/modify")
async def modify_antibiotic(abx_id: str, input: AntibioticModify, user: dict = Depends(get_current_user)):
    abx = await db.antibiotics.find_one({"_id": ObjectId(abx_id)})
    if not abx:
        raise HTTPException(status_code=404, detail="Antibiotic not found")
    event = input.model_dump()
    event["type"] = "modify"
    event["logged_at"] = datetime.now(timezone.utc).isoformat()
    update = {"$push": {"events": event}}
    set_fields = {}
    if input.new_drug_name:
        set_fields["drug_name"] = input.new_drug_name
    if input.new_dose_and_route:
        set_fields["dose_and_route"] = input.new_dose_and_route
    if input.new_frequency:
        set_fields["frequency"] = input.new_frequency
    if input.new_indication_type:
        set_fields["indication_type"] = input.new_indication_type
    if set_fields:
        update["$set"] = set_fields
    await db.antibiotics.update_one({"_id": ObjectId(abx_id)}, update)
    doc = await db.antibiotics.find_one({"_id": ObjectId(abx_id)})
    await _audit(user, "modify", "antibiotic", entity_id=abx_id,
                 study_id=doc.get("study_id"),
                 summary=f"{input.reason_for_change} on {doc.get('drug_name')}")
    return serialize(doc)

@api_router.put("/antibiotics/{abx_id}/stop")
async def stop_antibiotic(abx_id: str, input: AntibioticStop, user: dict = Depends(get_current_user)):
    abx = await db.antibiotics.find_one({"_id": ObjectId(abx_id)})
    if not abx:
        raise HTTPException(status_code=404, detail="Antibiotic not found")
    await db.antibiotics.update_one(
        {"_id": ObjectId(abx_id)},
        {"$set": {
            "status": "Inactive",
            "stop_datetime": input.stop_datetime,
            "stop_reason": input.stop_reason,
        }},
    )
    doc = await db.antibiotics.find_one({"_id": ObjectId(abx_id)})
    return serialize(doc)

@api_router.delete("/antibiotics/{abx_id}")
async def delete_antibiotic(abx_id: str, user: dict = Depends(get_current_user)):
    res = await db.antibiotics.delete_one({"_id": ObjectId(abx_id)})
    if res.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Antibiotic not found")
    return {"ok": True}



# ---------------- Audit Log (admin-only) ----------------
@api_router.get("/audit-logs")
async def list_audit_logs(
    user: dict = Depends(require_admin),
    study_id: Optional[str] = None,
    limit: int = 500,
):
    q = {}
    if study_id:
        q["study_id"] = study_id
    docs = await db.audit_logs.find(q).sort("timestamp", -1).to_list(min(limit, 2000))
    return [serialize(d) for d in docs]


# ---------------- CSV Export ----------------
PATIENT_FIELDS = ["study_id", "patient_name", "age", "gender", "icu_bed_number", "cr_number",
                  "admission_time", "admission_diagnosis", "comorbidities", "created_at"]
HOURLY_FIELDS = ["study_id", "log_time", "heart_rate", "systolic_bp", "diastolic_bp", "map",
                 "resp_rate", "temp_f", "spo2", "gcs",
                 "mech_vent", "on_o2_supplement", "vent_mode", "fio2", "peep", "p_peak",
                 "urine_output_ml_hr", "intake_fluid_ml_hr", "intake_feed_ml_hr", "other_notes",
                 "vaso_ne_dose", "vaso_adr_dose", "vaso_vasopressin_dose",
                 "vaso_dopamine_dose", "vaso_dobutamine_dose"]
DAILY_FIELDS = ["study_id", "study_day", "lab_time",
                "procalcitonin", "c_reactive_protein", "wbc",
                "neutrophil_count", "lymphocyte_count", "platelets",
                "hemoglobin", "inr",
                "creatinine", "bun", "bilirubin", "albumin",
                "sodium", "potassium", "chloride", "total_co2", "lactate",
                "ph", "pao2", "paco2", "hco3",
                "infection_identified", "infection_source", "infection_test"]
POCUS_FIELDS = ["study_id", "study_day", "pocus_datetime", "lung_findings",
                "ivc_diameter_max_cm", "ivc_collapsibility_index", "lvef_estimate", "rv_strain"]
OUTCOME_FIELDS = ["study_id", "antibiotics_started_time", "sepsis_onset_time",
                  "final_diagnosis", "icu_days_stay", "icu_outcome", "recovered_ward"]
ANTIBIOTIC_FIELDS = ["study_id", "antibiotic_id", "drug_name", "indication_type",
                     "start_datetime", "dose_and_route", "frequency",
                     "status", "stop_datetime", "stop_reason"]
ANTIBIOTIC_EVENT_FIELDS = ["study_id", "antibiotic_id", "drug_name_at_event_time",
                          "event_type", "change_datetime",
                          "reason_for_change", "new_drug_name",
                          "new_dose_and_route", "new_frequency",
                          "new_indication_type", "notes"]


def _rows_to_csv(rows: list, fields: list) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        clean = {}
        for f in fields:
            v = r.get(f)
            if isinstance(v, list):
                v = "|".join(str(x) for x in v)
            clean[f] = v if v is not None else ""
        writer.writerow(clean)
    return buf.getvalue()


@api_router.get("/export/zip")
async def export_zip(user: dict = Depends(require_admin)):
    patients = await db.patients.find({}).to_list(10000)
    hourly = await db.hourly_logs.find({}).to_list(100000)
    daily = await db.daily_assessments.find({}).to_list(100000)
    pocus = await db.pocus_entries.find({}).to_list(100000)
    outcomes = await db.outcomes.find({}).to_list(10000)
    antibiotics = await db.antibiotics.find({}).to_list(50000)

    # Flatten antibiotics rows
    abx_rows = []
    for a in antibiotics:
        row = dict(a)
        row["antibiotic_id"] = str(a.get("_id"))
        abx_rows.append(row)
    # Flatten antibiotic events
    event_rows = []
    for a in antibiotics:
        for ev in a.get("events", []) or []:
            event_rows.append({
                "study_id": a.get("study_id"),
                "antibiotic_id": str(a.get("_id")),
                "drug_name_at_event_time": a.get("drug_name"),
                "event_type": ev.get("type", ""),
                "change_datetime": ev.get("change_datetime"),
                "reason_for_change": ev.get("reason_for_change"),
                "new_drug_name": ev.get("new_drug_name"),
                "new_dose_and_route": ev.get("new_dose_and_route"),
                "new_frequency": ev.get("new_frequency"),
                "new_indication_type": ev.get("new_indication_type"),
                "notes": ev.get("notes"),
            })

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("patients.csv", _rows_to_csv(patients, PATIENT_FIELDS))
        zf.writestr("hourly_logs.csv", _rows_to_csv(hourly, HOURLY_FIELDS))
        zf.writestr("daily_assessments.csv", _rows_to_csv(daily, DAILY_FIELDS))
        zf.writestr("pocus_entries.csv", _rows_to_csv(pocus, POCUS_FIELDS))
        zf.writestr("outcomes.csv", _rows_to_csv(outcomes, OUTCOME_FIELDS))
        zf.writestr("antibiotics.csv", _rows_to_csv(abx_rows, ANTIBIOTIC_FIELDS))
        zf.writestr("antibiotic_events.csv", _rows_to_csv(event_rows, ANTIBIOTIC_EVENT_FIELDS))
    buf.seek(0)
    return StreamingResponse(
        buf, media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=icu_research_export.zip"},
    )


@api_router.get("/export/flat")
async def export_flat(user: dict = Depends(require_admin)):
    patients = await db.patients.find({}).to_list(10000)
    p_map = {p["study_id"]: p for p in patients}

    hourly = await db.hourly_logs.find({}).to_list(100000)
    daily = await db.daily_assessments.find({}).to_list(100000)
    pocus = await db.pocus_entries.find({}).to_list(100000)
    outcomes = await db.outcomes.find({}).to_list(10000)
    o_map = {o["study_id"]: o for o in outcomes}

    fields = (
        ["row_type"]
        + ["p_" + f for f in PATIENT_FIELDS]
        + ["h_" + f for f in HOURLY_FIELDS if f != "study_id"]
        + ["d_" + f for f in DAILY_FIELDS if f != "study_id"]
        + ["pocus_" + f for f in POCUS_FIELDS if f != "study_id"]
        + ["o_" + f for f in OUTCOME_FIELDS if f != "study_id"]
    )
    rows = []

    def _pat_cols(p):
        out = {}
        for f in PATIENT_FIELDS:
            v = p.get(f)
            if isinstance(v, list):
                v = "|".join(str(x) for x in v)
            out["p_" + f] = v if v is not None else ""
        return out

    def _out_cols(o):
        if not o:
            return {"o_" + f: "" for f in OUTCOME_FIELDS if f != "study_id"}
        return {"o_" + f: (o.get(f, "") if o.get(f) is not None else "")
                for f in OUTCOME_FIELDS if f != "study_id"}

    for h in hourly:
        p = p_map.get(h.get("study_id"))
        if not p: continue
        row = {"row_type": "hourly"}; row.update(_pat_cols(p))
        for f in HOURLY_FIELDS:
            if f == "study_id": continue
            v = h.get(f); row["h_" + f] = v if v is not None else ""
        row.update(_out_cols(o_map.get(h["study_id"])))
        rows.append(row)

    for d in daily:
        p = p_map.get(d.get("study_id"))
        if not p: continue
        row = {"row_type": "daily"}; row.update(_pat_cols(p))
        for f in DAILY_FIELDS:
            if f == "study_id": continue
            v = d.get(f); row["d_" + f] = v if v is not None else ""
        row.update(_out_cols(o_map.get(d["study_id"])))
        rows.append(row)

    for pc in pocus:
        p = p_map.get(pc.get("study_id"))
        if not p: continue
        row = {"row_type": "pocus"}; row.update(_pat_cols(p))
        for f in POCUS_FIELDS:
            if f == "study_id": continue
            v = pc.get(f); row["pocus_" + f] = v if v is not None else ""
        row.update(_out_cols(o_map.get(pc["study_id"])))
        rows.append(row)

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        writer.writerow(r)
    out = io.BytesIO(buf.getvalue().encode("utf-8"))
    return StreamingResponse(
        out, media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=icu_research_flat.csv"},
    )


@api_router.get("/export/xlsx")
async def export_xlsx(user: dict = Depends(require_admin)):
    """Per-patient Excel workbook: one sheet per Study_ID containing hourly logs (sequentially)
       plus a separate sheet per patient for daily labs, and an index sheet."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment

    patients = await db.patients.find({}).sort("created_at", 1).to_list(10000)
    hourly = await db.hourly_logs.find({}).to_list(200000)
    daily = await db.daily_assessments.find({}).to_list(100000)
    outcomes = await db.outcomes.find({}).to_list(10000)
    om = {o["study_id"]: o for o in outcomes}
    h_by_sid = {}
    for h in hourly:
        h_by_sid.setdefault(h.get("study_id"), []).append(h)
    d_by_sid = {}
    for d in daily:
        d_by_sid.setdefault(d.get("study_id"), []).append(d)

    wb = Workbook()
    ws_idx = wb.active
    ws_idx.title = "Cohort Index"
    headers = ["Study_ID", "Patient_Name", "Age", "Gender", "CR_Number",
               "ICU_Bed", "Admission_Time", "Diagnosis", "ICU_Outcome",
               "Recovered_Ward", "Hourly_Rows", "Daily_Rows"]
    ws_idx.append(headers)
    for c in ws_idx[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="E5E3DB")
    for p in patients:
        sid = p.get("study_id")
        o = om.get(sid) or {}
        ws_idx.append([
            sid, p.get("patient_name", ""), p.get("age"), p.get("gender"),
            p.get("cr_number", ""), p.get("icu_bed_number", ""),
            p.get("admission_time", ""), p.get("admission_diagnosis", ""),
            o.get("icu_outcome", ""), o.get("recovered_ward", ""),
            len(h_by_sid.get(sid, [])), len(d_by_sid.get(sid, [])),
        ])
    for col_idx in range(1, len(headers) + 1):
        ws_idx.column_dimensions[chr(64 + col_idx) if col_idx <= 26 else "AA"].width = 18

    def _safe_sheet_name(name: str) -> str:
        # Excel: max 31 chars, no /\?*[]:
        bad = '/\\?*[]:'
        cleaned = "".join("_" if c in bad else c for c in name)[:31]
        return cleaned or "Sheet"

    hourly_cols = [f for f in HOURLY_FIELDS if f != "study_id"]
    daily_cols = [f for f in DAILY_FIELDS if f != "study_id"]

    for p in patients:
        sid = p.get("study_id")
        # Hourly sheet
        sheet_name = _safe_sheet_name(sid)
        if sheet_name in wb.sheetnames:
            sheet_name = _safe_sheet_name(sid + "_H")
        ws = wb.create_sheet(sheet_name)
        # Patient header block
        ws.append([f"Patient: {p.get('patient_name','') or sid}  ·  Study_ID: {sid}"])
        ws["A1"].font = Font(bold=True, size=13)
        ws.append([f"CR#: {p.get('cr_number','')}    Bed: {p.get('icu_bed_number','')}    Age/Sex: {p.get('age')}/{p.get('gender')}"])
        ws.append([f"Admission: {p.get('admission_time','')}    Diagnosis: {p.get('admission_diagnosis','')}"])
        ws.append([])
        ws.append(["HOURLY CLINICAL LOG (sequential)"])
        ws["A5"].font = Font(bold=True)
        ws.append(hourly_cols)
        for c in ws[6]:
            c.font = Font(bold=True)
            c.fill = PatternFill("solid", fgColor="F3F1ED")
        rows = sorted(h_by_sid.get(sid, []), key=lambda r: r.get("log_time") or "")
        for r in rows:
            ws.append([r.get(k) if not isinstance(r.get(k), list) else "|".join(map(str, r.get(k))) for k in hourly_cols])
        # Auto width
        for col_idx, name in enumerate(hourly_cols, 1):
            letter = ws.cell(row=6, column=col_idx).column_letter
            ws.column_dimensions[letter].width = max(12, min(24, len(name) + 2))

        # Daily sheet
        d_sheet_name = _safe_sheet_name(sid + "_Labs")
        ws2 = wb.create_sheet(d_sheet_name)
        ws2.append([f"DAILY LABS · {sid}"])
        ws2["A1"].font = Font(bold=True, size=13)
        ws2.append([])
        ws2.append(daily_cols)
        for c in ws2[3]:
            c.font = Font(bold=True)
            c.fill = PatternFill("solid", fgColor="F3F1ED")
        d_rows = sorted(d_by_sid.get(sid, []), key=lambda r: (r.get("study_day") or 0, r.get("lab_time") or ""))
        for r in d_rows:
            ws2.append([r.get(k) for k in daily_cols])
        for col_idx, name in enumerate(daily_cols, 1):
            letter = ws2.cell(row=3, column=col_idx).column_letter
            ws2.column_dimensions[letter].width = max(12, min(24, len(name) + 2))

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": "attachment; filename=sepsiswatch_per_patient.xlsx"},
    )




# ---------------- Startup ----------------
@app.on_event("startup")
async def on_startup():
    await db.users.create_index("email", unique=True)
    await db.patients.create_index("study_id", unique=True)
    await db.hourly_logs.create_index([("study_id", 1), ("log_time", 1)])
    # Daily assessments are now one-to-many per (study_id, study_day) so no unique index.
    await db.daily_assessments.create_index([("study_id", 1), ("study_day", 1), ("lab_time", 1)])
    await db.pocus_entries.create_index([("study_id", 1), ("study_day", 1)])
    await db.outcomes.create_index("study_id", unique=True)

    async def _upsert_user(email, password, name, role):
        email = email.lower()
        existing = await db.users.find_one({"email": email})
        if existing is None:
            await db.users.insert_one({
                "email": email,
                "password_hash": hash_password(password),
                "name": name,
                "role": role,
                "created_at": datetime.now(timezone.utc).isoformat(),
            })
        else:
            updates = {"role": role}
            if not verify_password(password, existing["password_hash"]):
                updates["password_hash"] = hash_password(password)
            await db.users.update_one({"email": email}, {"$set": updates})

    await _upsert_user(os.environ["ADMIN_EMAIL"], os.environ["ADMIN_PASSWORD"], "Lead Researcher", "admin")
    if os.environ.get("USER_EMAIL"):
        await _upsert_user(os.environ["USER_EMAIL"], os.environ["USER_PASSWORD"], "ICU Researcher", "user")


@app.on_event("shutdown")
async def on_shutdown():
    client.close()


# ---------------- Mount ----------------
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
