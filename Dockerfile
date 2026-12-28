# ACT with in-the-wild learning (AirExo, ICRA 2024): training code, CPU or GPU.
#
#   docker build -t osrr/airexo__act-in-the-wild:demo .
#   docker run --rm osrr/airexo__act-in-the-wild:demo          # short demo, needs the network
#
# Training on the authors' sample data (see docker/README.md):
#   docker run --rm --gpus all --shm-size=8g -v <data>:/data -v <out>:/out \
#     osrr/airexo__act-in-the-wild:demo python train.py --ckpt_dir /out/run ...
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

RUN pip install --no-cache-dir \
        easydict==1.13 einops==0.8.0 ipython==8.29.0 matplotlib==3.9.2 \
        opencv-python-headless==4.10.0.84 transforms3d==0.4.2

RUN useradd --create-home --uid 1000 airexo

# ImageNet weights of the ResNet-18 backbone (45 MB), otherwise fetched at the first run
ENV TORCH_HOME=/opt/torch
RUN python -c "import torchvision; torchvision.models.resnet18(weights='IMAGENET1K_V1')" \
    && chmod -R a+rX /opt/torch

COPY . /opt/upstream
RUN python /opt/upstream/docker/configure.py /opt/upstream /opt/act \
    && chown -R airexo /opt/act

# PYTHONPATH: the authors import detr/util as "util", which needs "pip install -e detr" or this
ENV PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONPATH=/opt/act:/opt/act/detr
WORKDIR /opt/act
USER airexo
CMD ["bash", "/opt/upstream/docker/run_demo.sh"]
