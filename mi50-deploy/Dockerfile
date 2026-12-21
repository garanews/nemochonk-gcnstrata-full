FROM mixa3607/rocm-gfx906:7.14-complete
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq \
 && apt-get install -y -qq --no-install-recommends python3 python3-pip numactl curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
RUN pip3 install --break-system-packages --quiet "mistral-common==1.13.1" "pillow==13.0.0" opencv-python-headless numpy
ENV HSA_OVERRIDE_GFX_VERSION=9.0.6 OPENBLAS_NUM_THREADS=14
WORKDIR /work
EXPOSE 8080
CMD ["python3","-m","serve.nemo","--config","/configs/nemo.json"]
