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

def test_ticket_lookup():
    from tools import lookup_ticket
    assert lookup_ticket("demo-100")["status"] == "in_progress"
    assert lookup_ticket("unknown")["status"] == "not_found"

def test_vector_retrieval(monkeypatch):
    import app as service
    def fake_embed(texts):
        return [[1.0, 0.0] if ("verification code" in t.lower() and "password" not in t.lower())
                else [0.0, 1.0] for t in texts]
    service.collection.cache_clear()
    monkeypatch.setattr(service, "embed", fake_embed)
    try:
        assert service.retrieve("verification code", limit=1)[0]["id"] == "login"
    finally:
        service.collection.cache_clear()
