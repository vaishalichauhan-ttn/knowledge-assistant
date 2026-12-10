"""Workflow failures that map to POST /ask 503 (Spec 06)."""


class AnswerWorkflowError(Exception):
    """Invalid model output or internal workflow contract violation."""