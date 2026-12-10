from fastapi import APIRouter

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    """Public liveness check; exposes no data and requires no credentials."""
    return {"status": "ok"}