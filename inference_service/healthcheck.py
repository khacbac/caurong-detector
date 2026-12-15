"""Exit 0 when the gRPC server answers HealthCheck with ready=True, 1 otherwise.

Used by the Docker HEALTHCHECK so that docker compose starts the ingestion
service only once the model is loaded.
"""

from __future__ import annotations

import os
import sys

import grpc

from protos import detector_pb2, detector_pb2_grpc


def main() -> int:
    """Call HealthCheck on ``localhost:$GRPC_PORT`` with a short deadline."""
    address = f"localhost:{os.getenv('GRPC_PORT', '50051')}"
    with grpc.insecure_channel(address) as channel:
        stub = detector_pb2_grpc.VehicleDetectorStub(channel)
        try:
            reply = stub.HealthCheck(detector_pb2.HealthCheckRequest(), timeout=3)
        except grpc.RpcError:
            return 1
    return 0 if reply.ready else 1


if __name__ == "__main__":
    sys.exit(main())
