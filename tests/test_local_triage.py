from local_triage import classify_ticket

def test_login():
    assert classify_ticket("Login error")["category"] == "authentication"

def test_outage():
    assert classify_ticket("Service unavailable")["priority"] == "high"

def test_tracking():
    assert classify_ticket("Ticket status")["category"] == "tracking"

def test_other():
    assert classify_ticket("General question")["priority"] == "low"
