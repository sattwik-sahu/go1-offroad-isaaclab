# The unitree_go1_ros driver image plus the policy controller, for x86 PCs and ARM (Jetson).
# Easiest, builds both images for the computer it runs on:   cd deploy && docker compose build policy
# By hand, from the project folder, after the driver image exists:
#   docker build -f deploy/Dockerfile -t go1_control:policy .
# Policies are not part of the image. They are mounted from deploy/policies.
ARG BASE_IMAGE=go1_control:deploy
FROM ${BASE_IMAGE}
ARG ONNXRUNTIME_VERSION=1.32.0
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libyaml-cpp-dev ros-jazzy-ament-cmake-gtest \
    && rm -rf /var/lib/apt/lists/* \
    && case "$(uname -m)" in x86_64) A=x64 ;; aarch64) A=aarch64 ;; *) echo "unsupported CPU"; exit 1 ;; esac \
    && mkdir -p /opt/onnxruntime \
    && curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/onnxruntime-linux-${A}-${ONNXRUNTIME_VERSION}.tgz" \
       | tar -xz --strip-components=1 -C /opt/onnxruntime
COPY deploy/go1_policy_controller /policy_ws/src/go1_policy_controller
RUN . /opt/ros/jazzy/setup.sh && . /ros2_ws/install/setup.sh && cd /policy_ws \
    && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release
# The driver's entrypoint sources /ros2_ws; add the policy workspace on top.
RUN printf '#!/bin/bash\nset -e\nsource /policy_ws/install/setup.bash\nexec "$@"\n' > /policy_entrypoint.sh \
    && chmod 755 /policy_entrypoint.sh && echo "source /policy_ws/install/setup.bash" >> /root/.bashrc
ENTRYPOINT ["/policy_entrypoint.sh"]
CMD ["bash"]
