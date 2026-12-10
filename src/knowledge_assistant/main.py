from fastapi import FastAPI

from knowledge_assistant.api.routes import router

app = FastAPI(title="Secure Knowledge Assistant")
app.include_router(router)