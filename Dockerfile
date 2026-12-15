# syntax=docker/dockerfile:1
# Multi-target image for the Tây Cầu Rồng vehicle counter.
#   docker build --target inference  -t caurong/inference .
#   docker build --target ingestion  -t caurong/ingestion .
#   docker build --target camera-sim -t caurong/camera-sim .

# ---------- base: Python, gRPC runtime and the compiled contract ----------
FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
RUN pip install "grpcio==1.86.0" "protobuf==7.36.1"
COPY protos/ protos/

# ---------- inference: YOLO26 model behind the gRPC server (CPU) ----------
FROM base AS inference
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
# CPU-only PyTorch keeps the image small enough for an ARM/x86 edge gateway without a GPU.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install "ultralytics==8.4.229"
COPY inference_service/ inference_service/
COPY models/best.pt models/best.pt
ENV MODEL_PATH=/app/models/best.pt \
    DEVICE=cpu \
    CLASS_CONFIDENCE="car=0.45,motorbike=0.25,bus=0.25,truck=0.25" \
    GRPC_PORT=50051 \
    YOLO_OFFLINE=1
EXPOSE 50051
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=6 \
    CMD ["python", "-m", "inference_service.healthcheck"]
CMD ["python", "-m", "inference_service.server"]

# ---------- ingestion: reads the RTSP camera and calls the inference service ----------
FROM base AS ingestion
RUN pip install "opencv-python-headless==4.12.0.88" "numpy>=1.26" "prometheus-client==0.26.0"
COPY stream_ingestion/ stream_ingestion/
COPY monitoring/drift_reference.json monitoring/drift_reference.json
ENV RTSP_URL=rtsp://rtsp-server:8554/caurong \
    INFERENCE_ADDR=inference:50051 \
    CAMERA_ID=tay-cau-rong \
    SAMPLE_INTERVAL_S=15 \
    OUTPUT_CSV=/app/output/counts.csv
CMD ["python", "-m", "stream_ingestion.ingest"]

# ---------- camera-sim: replays a recorded video as a live RTSP camera ----------
FROM python:3.11-slim AS camera-sim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY simulator/media/ /media/
COPY simulator/publish_cameras.sh /simulator/publish_cameras.sh
ENV VIDEO=/media/sample_caurong.mp4 \
    RTSP_PUBLISH_URL=rtsp://rtsp-server:8554/caurong
# -re: real-time pace; -stream_loop -1: loop forever, like a camera that never stops.
CMD ["sh", "-c", "exec ffmpeg -hide_banner -loglevel warning -re -stream_loop -1 -i \"$VIDEO\" -c copy -rtsp_transport tcp -f rtsp \"$RTSP_PUBLISH_URL\""]
