import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import httpx
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

LOCAL_MODEL_ADDRESS = os.getenv("OLLAMA_URL")
MODEL_NAME = os.getenv("OLLAMA_MODEL")

class ChatRequest(BaseModel):
    message: str
    temperature: float = 0.7


class ChatResponse(BaseModel):
    response: str


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    payload = {
        "model": MODEL_NAME,
        "prompt": request.message,
        "stream": False,
        "options": {
            "temperature": request.temperature,
        },
    }

    try:
        async with httpx.AsyncClient(timeout=500.0) as client:
            resp = await client.post(
                f"{LOCAL_MODEL_ADDRESS.rstrip('/')}/api/generate",
                json=payload,
            )
            resp.raise_for_status()
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Ollama request timed out") from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text}",
        ) from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to reach Ollama at {LOCAL_MODEL_ADDRESS}: {exc}",
        ) from exc

    data = resp.json()
    return ChatResponse(response=data.get("response", ""))


@app.get("/health")
async def health():
    return {"status": "ok"}