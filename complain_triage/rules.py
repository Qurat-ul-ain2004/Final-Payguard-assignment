# Safety rules applied on top of the model output.
# Kept separate so they can be evaluated without an API key.

SENSITIVE_TERMS = [
    "unauthorized",
    "identity theft",
    "stolen card",
    "account hacked",
    "without permission",
    "legal action",
    "lawsuit",
    "sue you",
    "attorney",
    "lawyer",
    "police",
    "regulator",
    "scam",
    "fraud",
    "threatened"
]


def matched_terms(complaint):
    text = complaint.lower()
    return [term for term in SENSITIVE_TERMS if term in text]
