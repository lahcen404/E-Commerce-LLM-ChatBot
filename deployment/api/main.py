
import time

import requests
from fastapi import FastAPI, HTTPException

from schemas import ChatRequest, ChatResponse


VLLM_API_URL = "http://localhost:8000/v1"
MODEL_NAME = "qlora-ecommerce"

app = FastAPI(
    title="E-commerce Customer Support API",
    description="FastAPI backend powered by a fine-tuned QLoRA model.",
    version="1.0.0",
)


@app.get("/health")
def health_check():
    try:
        response = requests.get(
            f"{VLLM_API_URL}/models",
            timeout=5,
        )
        response.raise_for_status()

        return {
            "status": "healthy",
            "vllm": "connected",
            "model": MODEL_NAME,
        }

    except requests.RequestException:
        raise HTTPException(
            status_code=503,
            detail="vLLM server is unavailable.",
        )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    start_time = time.time()

    # Build the conversation history
    conversation = [
        {
            "role": message.role,
            "content": message.content,
        }
        for message in request.messages
    ]

    # Add the current user message
    conversation.append(
        {
            "role": "user",
            "content": request.message,
        }
    )

    payload = {
        "model": MODEL_NAME,
        "messages": conversation,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
    }

    try:
        response = requests.post(
            f"{VLLM_API_URL}/chat/completions",
            json=payload,
            timeout=120,
        )
        response.raise_for_status()
        result = response.json()

    except requests.RequestException as error:
        raise HTTPException(
            status_code=502,
            detail=f"Model inference failed: {error}",
        )

    elapsed_time = time.time() - start_time

    usage = result.get("usage", {})
    answer = result["choices"][0]["message"]["content"]

    return ChatResponse(
        response=answer,
        model=MODEL_NAME,
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0),
        total_tokens=usage.get("total_tokens", 0),
        latency_seconds=round(elapsed_time, 3),
    )
