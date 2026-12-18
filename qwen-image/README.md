# Qwen-Image 2.1 on Chalk

Photo in, photorealistic image out. One GPU, one script, using [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1).

## Deploy

You need [`uv`](https://docs.astral.sh/uv/) and a Chalk login.

```bash
chalk login
./deploy.py
```

It runs on a serverless H100 by default. To use a different GPU, set `GPU`, for example `GPU=nvidia-rtx-pro-6000 ./deploy.py`.

The first deploy builds the image and downloads about 32 GB of weights, so it takes a while. It prints a URL when it's ready.

## Use it

It scales to zero after 5 minutes idle, so you only pay while it's running. Wake it up first. This waits until a replica is ready, which takes about 2 minutes from zero:

```bash
curl https://<url>/health
```

Then send a photo:

```bash
curl -X POST https://<url>/generate \
  -F image=@me.jpg \
  -o out.png
```

Send up to 4 photos (`-F image=@a.jpg -F image=@b.jpg`) and change the look with `-F prompt="..."`. Optional: `-F steps=40`, `-F seed=42`.

To make the URL private, add `authenticated=True` to the `ScalingGroup` in `deploy.py`. Then send a Chalk token with each request:

```bash
curl -X POST https://<url>/generate \
  -H "Authorization: Bearer $(chalk token get)" \
  -F image=@me.jpg \
  -o out.png
```

## Use your own weights

To use a LoRA, upload it to the `qwen-image-lora` volume, then run `./deploy.py` again. The server loads the first `.safetensors` file it finds there.

```python
from chalkcompute import Volume
Volume("qwen-image-lora").put_file_from_path("my_style.safetensors", "my_style.safetensors")
```

To use different base weights, change `MODEL` in `deploy.py` to another Hugging Face repo. For example, `Qwen/Qwen-Image-2.1-Turbo` is faster.

## As a Chalk function instead

This demo is a scaling group with an HTTP API. You can also run the same model as a [Chalk function](https://docs.chalk.ai/docs/compute/functions), which you call from Python (or Chalk SQL) instead of over HTTP. Functions add retries, rate and concurrency limits, and queue-based autoscaling.

```python
import io

import chalkcompute
from chalkcompute import ComputeClass, ExecutionBackend, Image

image = (
    Image.base("pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime")
    .pip_install(["diffusers==0.43.0", "transformers==5.19.0", "accelerate==1.15.0", "pillow==12.3.0"])
    .env({"HF_HOME": "/tmp/hf"})
)

pipe = None


@chalkcompute.function(
    image=image,
    gpu="nvidia-h100-80gb",
    compute_class=ComputeClass.HOST,
    execution_target=ExecutionBackend.SERVERLESS,
    cpu="8",
    memory="96Gi",
    min_replicas=0,
    max_replicas=1,
    call_timeout=600,
)
def photoreal(photo: bytes, prompt: str) -> bytes:
    global pipe
    import torch
    from diffusers import QwenImage21Pipeline
    from PIL import Image as PILImage

    if pipe is None:
        pipe = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1", torch_dtype=torch.bfloat16).to("cuda")

    out = pipe(prompt=prompt, image=[PILImage.open(io.BytesIO(photo)).convert("RGB")]).images[0]
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


if __name__ == "__main__":
    png = photoreal.remote(open("me.jpg", "rb").read(), "Turn this into a realistic photograph of the same person.")
    open("out.png", "wb").write(png)
```

Running the script deploys the function and calls it. To call it later without redeploying, use `chalkcompute.RemoteFunction.from_name("photoreal")`.

Functions also accept `enable_snapshots=True`, which starts new replicas from a warm memory snapshot instead of loading the model from scratch.

## Clean up

```bash
uv run --with chalkcompute python -c "from chalkcompute import ScalingGroup; ScalingGroup.from_name('qwen-image').delete()"
```
