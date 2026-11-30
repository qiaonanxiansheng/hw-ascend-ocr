#!/bin/bash
#
# 构建脚本: 从 config.yaml 读取 chip, 自动选择对应的 CANN 基础镜像后构建。
#
# 目的: 让 config.yaml 的 chip 成为唯一需要维护的地方。
#   改 chip -> 自动确定基础镜像系列、镜像 tag、模型目录、soc_version。
#
# 映射关系:
#   310 系列(310 / 310P / 310P3) -> 310p 基础镜像
#   910 系列(910B3 / 910B4 ...)  -> 910b 基础镜像
#
# 用法:
#   bash build.sh
#
# 可用环境变量覆盖基础镜像(临时调试用):
#   BASE_IMAGE=xxx bash build.sh
#
set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# 从 config.yaml 读取 chip(唯一需要维护的地方)
CHIP=$(python -c "import yaml; print((yaml.safe_load(open('config.yaml', encoding='utf-8')) or {}).get('chip') or '')")
if [ -z "$CHIP" ]; then
    echo "[build] 错误: config.yaml 未配置 chip"
    exit 1
fi

# chip -> 基础镜像映射(310 系列 -> 310p, 910 系列 -> 910b)
case "$CHIP" in
    310*)
        BASE_IMAGE="${BASE_IMAGE:-swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-310p-ubuntu22.04-py3.11-devel}"
        ;;
    910*)
        BASE_IMAGE="${BASE_IMAGE:-swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.11-devel}"
        ;;
    *)
        echo "[build] 错误: 无法根据 chip=${CHIP} 确定基础镜像(只支持 310* / 910*), 请显式设置 BASE_IMAGE 环境变量"
        exit 1
        ;;
esac

echo "[build] chip=${CHIP} -> BASE_IMAGE=${BASE_IMAGE}"
docker build --build-arg BASE_IMAGE="$BASE_IMAGE" -t "ascend-ocr:${CHIP}" .
