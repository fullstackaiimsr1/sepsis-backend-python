"""Backend API tests for ICU Sepsis Research app."""
import os
import io
import zipfile
import uuid
import pytest
import requests

BASE_URL = os.environ.get("REACT_APP_BACKEND_URL", "https://clinical-data-vault-2.preview.emergentagent.com").rstrip("/")
EMAIL = "researcher@icu.org"
PASSWORD = "ResearchICU2026"


@pytest.fixture(scope="session")
def client():
    s = requests.Session()
    s.headers.update({"Content-Type": "application/json"})
    return s


@pytest.fixture(scope="session")
def auth_client(client):
    r = client.post(f"{BASE_URL}/api/auth/login", json={"email": EMAIL, "password": PASSWORD})
    assert r.status_code == 200, f"Login failed: {r.status_code} {r.text}"
    data = r.json()
    assert "access_token" in data and data["email"] == EMAIL
    # cookie should be set on session automatically
    return client


@pytest.fixture(scope="session")
def study_id():
    return f"TEST_{uuid.uuid4().hex[:8]}"


# ---------- Auth ----------
def test_login_wrong_password(client):
    r = requests.post(f"{BASE_URL}/api/auth/login", json={"email": EMAIL, "password": "wrong"})
    assert r.status_code == 401


def test_auth_me_unauthenticated():
    r = requests.get(f"{BASE_URL}/api/auth/me")
    assert r.status_code == 401


def test_auth_me_authenticated(auth_client):
    r = auth_client.get(f"{BASE_URL}/api/auth/me")
    assert r.status_code == 200
    assert r.json()["email"] == EMAIL


# ---------- Patients ----------
def test_list_patients_requires_auth():
    r = requests.get(f"{BASE_URL}/api/patients")
    assert r.status_code == 401


def test_list_patients_ok(auth_client):
    r = auth_client.get(f"{BASE_URL}/api/patients")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_create_patient_invalid_age(auth_client, study_id):
    r = auth_client.post(f"{BASE_URL}/api/patients", json={
        "study_id": study_id + "_badage", "age": 5, "gender": "M",
        "admission_time": "2026-01-01T08:00:00Z",
        "admission_diagnosis": "Sepsis", "comorbidities": [], "apache_ii_score": 10,
    })
    assert r.status_code == 422


def test_create_patient_invalid_apache(auth_client, study_id):
    r = auth_client.post(f"{BASE_URL}/api/patients", json={
        "study_id": study_id + "_badap", "age": 40, "gender": "M",
        "admission_time": "2026-01-01T08:00:00Z",
        "admission_diagnosis": "Sepsis", "comorbidities": [], "apache_ii_score": 200,
    })
    assert r.status_code == 422


def test_create_patient_success(auth_client, study_id):
    payload = {
        "study_id": study_id, "age": 55, "gender": "M",
        "admission_time": "2026-01-01T08:00:00Z",
        "admission_diagnosis": "Septic shock",
        "comorbidities": ["DM", "HTN"], "apache_ii_score": 22,
    }
    r = auth_client.post(f"{BASE_URL}/api/patients", json=payload)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["study_id"] == study_id and d["age"] == 55
    assert d["comorbidities"] == ["DM", "HTN"]


def test_create_patient_duplicate(auth_client, study_id):
    payload = {
        "study_id": study_id, "age": 55, "gender": "M",
        "admission_time": "2026-01-01T08:00:00Z",
        "admission_diagnosis": "x", "comorbidities": [], "apache_ii_score": 10,
    }
    r = auth_client.post(f"{BASE_URL}/api/patients", json=payload)
    assert r.status_code == 409


def test_get_patient(auth_client, study_id):
    r = auth_client.get(f"{BASE_URL}/api/patients/{study_id}")
    assert r.status_code == 200
    assert r.json()["study_id"] == study_id


def test_update_patient(auth_client, study_id):
    r = auth_client.put(f"{BASE_URL}/api/patients/{study_id}", json={"age": 60})
    assert r.status_code == 200
    assert r.json()["age"] == 60


# ---------- Hourly ----------
def test_hourly_invalid_hr(auth_client, study_id):
    r = auth_client.post(f"{BASE_URL}/api/patients/{study_id}/hourly", json={
        "log_time": "2026-01-01T09:00:00Z", "heart_rate": 500,
    })
    assert r.status_code == 422


def test_hourly_create_and_list(auth_client, study_id):
    r = auth_client.post(f"{BASE_URL}/api/patients/{study_id}/hourly", json={
        "log_time": "2026-01-01T09:00:00Z", "heart_rate": 110, "map": 55,
        "gcs": 10, "mech_vent": True, "vent_mode": "AC", "fio2": 60,
        "spo2": 95, "urine_output_ml_hr": 30, "vasopressor_dose": 0.1,
    })
    assert r.status_code == 200, r.text
    log_id = r.json()["id"]
    r2 = auth_client.get(f"{BASE_URL}/api/patients/{study_id}/hourly")
    assert r2.status_code == 200 and len(r2.json()) >= 1
    # delete
    r3 = auth_client.delete(f"{BASE_URL}/api/hourly/{log_id}")
    assert r3.status_code == 200


# ---------- Daily ----------
def test_daily_upsert(auth_client, study_id):
    r = auth_client.put(f"{BASE_URL}/api/patients/{study_id}/daily", json={
        "study_day": 1, "platelets": 80, "bilirubin": 3, "creatinine": 2, "pao2": 200,
    })
    assert r.status_code == 200
    # upsert again
    r2 = auth_client.put(f"{BASE_URL}/api/patients/{study_id}/daily", json={
        "study_day": 1, "platelets": 50,
    })
    assert r2.status_code == 200
    assert r2.json()["platelets"] == 50
    # day 2
    r3 = auth_client.put(f"{BASE_URL}/api/patients/{study_id}/daily", json={"study_day": 2})
    assert r3.status_code == 200


# ---------- POCUS ----------
def test_pocus_crud(auth_client, study_id):
    r = auth_client.post(f"{BASE_URL}/api/patients/{study_id}/pocus", json={
        "study_day": 1, "pocus_datetime": "2026-01-01T10:00:00Z",
        "lung_usg_score": 12, "ivc_diameter_max_cm": 2.0,
        "ivc_collapsibility_index": 30, "lvef_estimate": "50-55%", "rv_strain": False,
    })
    assert r.status_code == 200, r.text
    pid = r.json()["id"]
    r2 = auth_client.get(f"{BASE_URL}/api/patients/{study_id}/pocus")
    assert r2.status_code == 200 and len(r2.json()) >= 1
    r3 = auth_client.delete(f"{BASE_URL}/api/pocus/{pid}")
    assert r3.status_code == 200


# ---------- Outcomes ----------
def test_outcomes_upsert(auth_client, study_id):
    r = auth_client.put(f"{BASE_URL}/api/patients/{study_id}/outcomes", json={
        "antibiotics_started_time": "2026-01-01T09:30:00Z",
        "sepsis_onset_time": "2026-01-01T08:30:00Z",
        "developed_mods": True, "final_diagnosis": "Septic shock with MODS",
        "icu_mortality": False,
    })
    assert r.status_code == 200
    assert r.json()["developed_mods"] is True


# ---------- Export ----------
def test_export_zip(auth_client):
    r = auth_client.get(f"{BASE_URL}/api/export/zip")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/zip")
    z = zipfile.ZipFile(io.BytesIO(r.content))
    names = set(z.namelist())
    assert names == {"patients.csv", "hourly_logs.csv", "daily_assessments.csv",
                     "pocus_entries.csv", "outcomes.csv"}


def test_export_flat(auth_client):
    r = auth_client.get(f"{BASE_URL}/api/export/flat")
    assert r.status_code == 200
    assert "text/csv" in r.headers["content-type"]
    assert "row_type" in r.text.splitlines()[0]


# ---------- Delete cascades ----------
def test_delete_patient_cascade(auth_client, study_id):
    r = auth_client.delete(f"{BASE_URL}/api/patients/{study_id}")
    assert r.status_code == 200
    r2 = auth_client.get(f"{BASE_URL}/api/patients/{study_id}")
    assert r2.status_code == 404
    r3 = auth_client.get(f"{BASE_URL}/api/patients/{study_id}/hourly")
    assert r3.status_code == 200 and r3.json() == []
