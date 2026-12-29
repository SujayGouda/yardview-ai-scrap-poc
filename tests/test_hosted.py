"""Test hosted authentication, health probe, and protected demo API without model download."""
import base64
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["YARDVIEW_DEMO_USER"] = "test"
os.environ["YARDVIEW_DEMO_PASSWORD"] = "test-only-not-a-real-secret"
from wsgi import application

def basic(user, password):
    return {"Authorization": "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()}

if __name__ == "__main__":
    valid = basic("test", "test-only-not-a-real-secret")
    with application.test_client() as c:
        assert c.get("/healthz").json == {"status": "ok"}
        assert c.get("/").status_code == 401
        assert c.get("/static/app.js").status_code == 401
        assert c.get("/api/status", headers=basic("test", "wrong")).status_code == 401
        assert c.get("/", headers=valid).status_code == 200
        assert c.get("/api/status", headers=valid).json["mode"] == "real zero-shot inference"
        for _ in range(2):
            r = c.post("/api/volume", headers=valid, data={"synthetic":"true"})
            assert r.status_code == 200 and r.json["source"] == "synthetic_math_fixture"
            assert r.headers["Cache-Control"] == "no-store"
        assert c.post("/api/detect", headers=valid, data={}).status_code == 400
    print("PASS: authentication, liveness, protected static assets and APIs, request slot release")
