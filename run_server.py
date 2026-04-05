"""Entry point — run this to start the PPE detection web server."""
import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "web_app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,       # single worker so model is loaded once
        log_level="info",
    )
