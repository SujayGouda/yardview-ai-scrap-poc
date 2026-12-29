"""Authenticated single-worker WSGI entry point; do not expose app.py directly."""
import hmac
import os
import threading
from flask import g, jsonify, request
from app import app

def configure_hosted(application, username, password):
    if not username or not password or len(password) < 16:
        raise RuntimeError("Set YARDVIEW_DEMO_USER and YARDVIEW_DEMO_PASSWORD (at least 16 characters).")
    slot = threading.BoundedSemaphore(1)
    expected_user, expected_password = username.encode(), password.encode()

    @application.get("/healthz")
    def health():
        return jsonify(status="ok")

    @application.before_request
    def protect():
        if request.path == "/healthz":
            return None
        auth = request.authorization
        valid_user = hmac.compare_digest((auth.username or "").encode(), expected_user) if auth and auth.type == "basic" else False
        valid_password = hmac.compare_digest((auth.password or "").encode(), expected_password) if auth and auth.type == "basic" else False
        if not (valid_user and valid_password):
            return jsonify(error="Authentication required."), 401, {"WWW-Authenticate": 'Basic realm="YardView Demo", charset="UTF-8"'}
        if request.path in ("/api/detect", "/api/volume") and request.method == "POST":
            if not slot.acquire(blocking=False):
                return jsonify(error="Another analysis is running. Please retry when it finishes."), 429, {"Retry-After": "15"}
            g.yardview_slot = True

    @application.teardown_request
    def release(_exc):
        if g.pop("yardview_slot", False):
            slot.release()

    @application.after_request
    def headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response
    return application

application = configure_hosted(app, os.environ.get("YARDVIEW_DEMO_USER", ""), os.environ.get("YARDVIEW_DEMO_PASSWORD", ""))
