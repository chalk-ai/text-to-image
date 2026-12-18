import io
import os
import random
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from diffusers import QwenImage21Pipeline
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import Response
from huggingface_hub import snapshot_download
from PIL import Image

MODEL = os.environ.get("MODEL", "Qwen/Qwen-Image-2.1")
LORA_DIR = Path("/lora")
DEFAULT_PROMPT = (
    "Turn this into a realistic photograph of the same person. Keep their face and identity. "
    "Natural skin texture, soft natural lighting, shot on a 35mm camera, sharp detail."
)

pipe = None
gpu = threading.Lock()


def load():
    global pipe
    path = snapshot_download(MODEL)
    pipe = QwenImage21Pipeline.from_pretrained(path, torch_dtype=torch.bfloat16).to("cuda")

    # Drop a LoRA (.safetensors) into the volume to swap in your own style.
    loras = sorted(LORA_DIR.glob("*.safetensors")) if LORA_DIR.exists() else []
    if loras:
        print(f"loading lora {loras[0].name}")
        pipe.load_lora_weights(str(LORA_DIR), weight_name=loras[0].name)

    pipe.set_progress_bar_config(disable=True)
    print("model ready")


@asynccontextmanager
async def lifespan(app):
    load()
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"ok": True, "model": MODEL}


@app.post("/generate")
def generate(
    image: list[UploadFile] = File(...),
    prompt: str = Form(DEFAULT_PROMPT),
    steps: int = Form(40),
    seed: int | None = Form(None),
):
    inputs = [Image.open(io.BytesIO(f.file.read())).convert("RGB") for f in image[:4]]
    seed = seed if seed is not None else random.randrange(2**31)

    with gpu:
        out = pipe(
            prompt=prompt,
            image=inputs,
            num_inference_steps=steps,
            generator=torch.Generator("cuda").manual_seed(seed),
        ).images[0]

    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png", headers={"X-Seed": str(seed)})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
