"""HTTP contract errors for POST /ask (Spec 04)."""


class AskUnauthorized(Exception):
    """Missing or invalid bearer credentials."""


class AskInvalidQuestion(Exception):
    """Malformed JSON or question payload."""


class AskServiceUnavailable(Exception):
    """Answer handler unavailable or returned an invalid result."""