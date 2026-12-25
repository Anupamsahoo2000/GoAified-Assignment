import uvicorn


def main() -> None:
    """Run the HR & IT Helpdesk FastAPI server."""
    uvicorn.run(
        "goaified_assignment.api.app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )
