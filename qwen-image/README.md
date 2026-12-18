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

## Clean up

```bash
uv run --with chalkcompute python -c "from chalkcompute import ScalingGroup; ScalingGroup.from_name('qwen-image').delete()"
```
