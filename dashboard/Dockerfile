# BloomBee dashboard image: any BloomBee image + the web UI dependencies.
#
#   docker build -f dashboard/Dockerfile -t bloombee-dashboard .                       # on top of bloombee-sim:cpu
#   docker build -f dashboard/Dockerfile --build-arg BASE_IMAGE=bloombee:0.1.0-cpu -t bloombee-dashboard .
#
# The base image provides torch/hivemind/transformers (and, for bloombee-sim, the baked
# model weights the chat client needs). Only the small web stack is added here.
ARG BASE_IMAGE=bloombee-sim:cpu
FROM ${BASE_IMAGE}

RUN python -m pip install --no-cache-dir "fastapi>=0.110" "uvicorn>=0.29" "docker>=7.0"

# Re-install BloomBee from this checkout so the image always has the current dashboard code,
# whatever version of the code the base image was built from.
COPY . /opt/bloombee-src
RUN python -m pip install --no-cache-dir --no-build-isolation --no-deps /opt/bloombee-src \
    && rm -rf /opt/bloombee-src \
    && python -c "import bloombee.dashboard.app, fastapi, uvicorn, docker; print('dashboard ok')"

EXPOSE 8080
ENTRYPOINT ["python", "-m", "bloombee.cli.run_dashboard"]
