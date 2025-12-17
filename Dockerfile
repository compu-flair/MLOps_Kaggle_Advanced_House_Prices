FROM python:3.11-slim

# Improve Python runtime behavior
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Working directory inside the container
WORKDIR /workspace

# System dependencies for building some Python packages
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential gcc g++ \
        libffi-dev libxml2-dev libxslt1-dev \
        git && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN python -m pip install --upgrade pip && \
    python -m pip install --no-cache-dir -r requirements.txt

# Copy project code
COPY . .

# Default behavior: try to run a training script or open a shell for debugging
ENTRYPOINT ["bash","-lc"]
CMD ["if [ -f train.py ]; then python train.py --config-name=${CONFIG_NAME:-default}; elif [ -d src ]; then python -m src.train --config-name=${CONFIG_NAME:-default}; else echo 'No training entry point found. Mount train.py or a src.train module, then rerun with CONFIG_NAME as needed.'; exec bash; fi"]