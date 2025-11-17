from fastapi import FastAPI
from app.routes import documents, search
from app.errors import (
    http_exception_handler,
    validation_exception_handler,
    global_exception_handler
)
from fastapi.exceptions import RequestValidationError
from fastapi import HTTPException

# Initialize FastAPI app
app = FastAPI(title="Semantic Search Practical App")

# Register exception handlers
app.add_exception_handler(HTTPException, http_exception_handler)
app.add_exception_handler(RequestValidationError, validation_exception_handler)
app.add_exception_handler(Exception, global_exception_handler)

# Include routers
app.include_router(documents.router)
app.include_router(search.router)

# Root endpoint
@app.get("/")
def root():
    return {"message": "Vector Search using HuggingFace and FAISS"}
