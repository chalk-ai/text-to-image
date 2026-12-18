#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["chalkcompute==2.15.6"]
# ///
import os
from pathlib import Path

from chalkcompute import (
    ComputeClass,
    ExecutionBackend,
    Image,
    ReadinessProbe,
    ScaleFromZeroRequestPolicy,
    ScalingGroup,
    Volume,
)

HERE = Path(__file__).parent
GPU = os.environ.get("GPU", "nvidia-h100-80gb")

image = (
    Image.base("pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime")
    .pip_install(
        [
            "diffusers==0.43.0",
            "transformers==5.19.0",
            "accelerate==1.15.0",
            "safetensors==0.8.0",
            "huggingface-hub==1.33.0",
            "pillow==12.3.0",
            "fastapi==0.143.0",
            "python-multipart",
            "uvicorn[standard]==0.54.0",
        ]
    )
    # Serverless replicas have a small disk; /tmp is in memory, so the weights go there.
    .env({"HF_HOME": "/tmp/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(str(HERE / "server.py"), "/app/server.py", strategy="copy")
    .workdir("/app")
)

# Put your own LoRA here: Volume("qwen-image-lora").put_file_from_path("my_style.safetensors", "my_style.safetensors")
lora = Volume("qwen-image-lora")
lora.reload()

sg = ScalingGroup(
    name="qwen-image",
    image=image,
    gpu=GPU,
    compute_class=ComputeClass.HOST,
    execution_target=ExecutionBackend.SERVERLESS,
    cpu="8",
    memory="96Gi",
    env={"MODEL": "Qwen/Qwen-Image-2.1"},
    volumes=[lora.mount("/lora")],
    entrypoint=["python", "/app/server.py"],
    port=8080,
    readiness_probe=ReadinessProbe.http("/health", period_seconds=10),
    # Scale to zero when idle. A request that arrives while it's at zero waits for a replica to start.
    min_replicas=0,
    max_replicas=1,
    shutdown_delay_seconds=300,
    scale_from_zero_request_policy=ScaleFromZeroRequestPolicy.HOLD,
)
sg.deploy(build_timeout=2400.0, ready_timeout=2400.0)
print("url:", sg.web_url)
