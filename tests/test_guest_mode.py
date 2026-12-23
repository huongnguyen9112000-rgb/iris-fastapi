from fastapi.testclient import TestClient

from app import app


def test_guest_can_open_iris_app_without_login():
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert "Guest Mode" in response.text or "authModal" in response.text
    assert "currentUser = localStorage.getItem('iris_user') || 'guest'" in response.text


def test_guest_analytics_and_history_endpoints_are_public():
    client = TestClient(app)
    assert client.get("/logs").status_code == 200
    assert client.get("/stats").status_code == 200
    assert client.get("/export/json").status_code == 200
