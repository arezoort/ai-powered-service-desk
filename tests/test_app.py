from fastapi.testclient import TestClient
from app import app, cosine

client = TestClient(app)

def test_health():
    assert client.get("/health").json() == {"status": "ok"}

def test_invalid_request():
    assert client.post("/answer", json={"message": ""}).status_code == 422

def test_cosine():
    assert cosine([1, 0], [1, 0]) == 1
    assert cosine([1, 0], [0, 1]) == 0

def test_missing_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert client.post("/classify", json={"message": "Cannot log in"}).status_code == 503
