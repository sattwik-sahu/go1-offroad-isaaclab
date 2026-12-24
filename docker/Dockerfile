# Training image for go1_offroad: a thin layer on NVIDIA's Isaac Lab image.
# The project itself is NOT copied in. It is bind-mounted at run time, so code edits need no rebuild
# and every output lands directly on the host.
ARG BASE_IMAGE=nvcr.io/nvidia/isaac-lab:3.0.0
FROM ${BASE_IMAGE}

USER root
# Extras the base image lacks; the leapp pin is the one in Isaac Lab 3.0.0's own pyproject.toml.
RUN uv pip freeze --python /opt/isaaclab-venv/bin/python --exclude-editable | grep -E '^[A-Za-z0-9_.-]+==' > /tmp/frozen.txt \
 && uv pip install --no-cache --python /opt/isaaclab-venv/bin/python --prerelease allow -c /tmp/frozen.txt \
      "wandb==0.26.1" "leapp==0.7.2" "moviepy>=1.0.3,<2.0.0.dev0" "onnxruntime==1.32.0"

# Isaac Lab finds downstream tasks through the "isaaclab.tasks" entry point of installed packages.
# The source is mounted later, so register only the metadata here (mirrors pyproject.toml).
RUN SP=$(/opt/isaaclab-venv/bin/python -c "import site; print(site.getsitepackages()[0])") \
 && D=$SP/go1_offroad-0.1.0.dist-info && mkdir -p $D \
 && printf 'Metadata-Version: 2.1\nName: go1_offroad\nVersion: 0.1.0\n' > $D/METADATA \
 && printf '[isaaclab.tasks]\ngo1_offroad = go1_offroad.tasks\n' > $D/entry_points.txt \
 && touch $D/RECORD && echo docker > $D/INSTALLER
USER isaaclab

# `go1_offroad` is found through PYTHONPATH and its task entry point through the mounted project.
ENV PYTHONPATH=/workspace/go1_offroad/src \
    PATH=/opt/isaaclab-venv/bin:${PATH} \
    PYTHONUNBUFFERED=1
WORKDIR /workspace/go1_offroad
ENTRYPOINT []
CMD ["bash"]
