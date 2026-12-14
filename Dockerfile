# Use an official Python runtime with build tools
FROM python:3.9

# Install required system dependencies for audio processing, compilation, and BirdNET
RUN apt-get update && apt-get install -y \
    libgomp1 \
    build-essential \
    ffmpeg \
    libsndfile1-dev \
    libasound2-dev \
    portaudio19-dev \
    && rm -rf /var/lib/apt/lists/*



# Set the working directory in the container
WORKDIR /app

# Configure pip for better timeout handling
RUN pip config set global.timeout 300
RUN pip config set global.retries 3
# Newer pip/wheel avoid hash mismatches with aarch64 wheels
RUN python -m pip install --upgrade pip setuptools wheel

# Install PyTorch separately to ensure compatibility with system CUDA if needed
# Pinned: torchaudio>=2.9 removed torchaudio.sox_effects (used in data/bird_dataset.py)
RUN pip install --no-cache-dir --timeout 300 torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1

# Explicitly install TensorFlow for BirdNET-Analyzer
RUN pip install --no-cache-dir --timeout 600 tensorflow

# Copy and install other requirements
COPY requirements.txt .
# Remove torch dependencies from requirements.txt to avoid conflicts
# This is a safe way to handle cases where torch is also in requirements
RUN sed -i '/^torch$/d; /^torchaudio$/d; /^torchvision$/d' requirements.txt
RUN pip install --no-cache-dir --timeout 300 -r requirements.txt

# Ensure ONNX tooling is present for export workflows
RUN pip install --no-cache-dir --timeout 300 onnx onnxruntime "ml-dtypes>=0.5.0"

# Install packages with retry logic for birdnetlib specifically
RUN pip install --no-cache-dir --timeout 300 \
    numpy pandas resampy matplotlib seaborn scikit-learn \
    hydra-core omegaconf tqdm librosa torchsummary

# Install birdnetlib separately with multiple retries
RUN for i in 1 2 3; do \
    pip install --no-cache-dir --timeout 600 birdnetlib && break || \
    (echo "Attempt $i failed, retrying..." && sleep 10); \
    done

# Copy the rest of the application code
COPY . .

# Create necessary directories with proper permissions
RUN mkdir -p /app/logs && chmod -R 777 /app/logs
RUN mkdir -p /app/benchmark/benchmark_results && chmod -R 777 /app/benchmark/benchmark_results

# Set environment variables for audio processing
ENV PYTHONPATH="/app"
ENV MATPLOTLIB_BACKEND="Agg"
ENV PYTHONIOENCODING=UTF-8

# Non è più necessario creare utenti/gruppi o cambiare USER
# I comandi verranno eseguiti come root (o l'utente predefinito dell'immagine base)

# Set the default command to run when the container starts
# Default to training, but can be overridden for benchmarking
CMD ["python", "train.py"] 
