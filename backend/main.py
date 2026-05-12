from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import cases, analyze, graph

app = FastAPI(title="Medical Decision Support System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(cases.router, prefix="/api")
app.include_router(analyze.router, prefix="/api")
app.include_router(graph.router, prefix="/api")

@app.get("/health")
def health_check():
    return {"status": "ok"}
