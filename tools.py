# Read-only tool for a small demonstration service desk.
TICKETS = {
    "DEMO-100": {"status": "in_progress", "department": "Technical Support"},
    "DEMO-101": {"status": "resolved", "department": "Customer Support"},
}

def lookup_ticket(reference):
    return TICKETS.get(reference.upper(), {"status": "not_found"})

TICKET_TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_ticket",
        "description": "Look up a synthetic demo ticket by its reference number.",
        "parameters": {
            "type": "object",
            "properties": {"reference": {"type": "string"}},
            "required": ["reference"],
            "additionalProperties": False
        }
    }
}
