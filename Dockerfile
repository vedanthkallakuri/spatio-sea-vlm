FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu124 --no-deps torchvision==0.21.0 \
    && python -m pip install --no-cache-dir -r requirements.txt transformers==4.51.3

COPY scripts/evaluation/flsea_eval.py ./
ENTRYPOINT ["python", "-u", "/app/flsea_eval.py"]
