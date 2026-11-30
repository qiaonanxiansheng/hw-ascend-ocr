# 推荐使用 build.sh 构建: 它会读取 config.yaml 的 chip 自动注入对应系列的 BASE_IMAGE
#   bash build.sh
# 下面默认值仅为兜底(直接 docker build 不传 build-arg 时生效), 对应 910 系列。
# 310 系列请用 build.sh, 或手动 --build-arg BASE_IMAGE=<310p 镜像>。
ARG BASE_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.11-devel
FROM ${BASE_IMAGE}

# pip 使用清华源
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# Install Python dependencies
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

# Copy project
WORKDIR /workspace
COPY . /workspace
RUN chmod +x /workspace/entrypoint.sh

# Expose OCR service port
EXPOSE 13502

# Entrypoint: 按需转换模型后启动服务
# 通过 -e CONVERT_MODELS=auto|always|never 控制是否转换模型(默认 auto: 缺失才转换)
ENTRYPOINT ["/bin/bash", "/workspace/entrypoint.sh"]

# Default command: start OCR API service
CMD []
