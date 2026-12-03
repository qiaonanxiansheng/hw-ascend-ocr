# ascend-ocr

基于 Ascend NPU 的原生 OCR 引擎（纯 AscendCL 推理，无 PyTorch/CUDA 依赖），提供 REST API 服务，默认端口 13502。

## Docker 部署

### 1. 配置

编辑 `config.yaml`（唯一需要维护的地方）：

```yaml
chip: "910B4-1"   # 你的芯片型号：310 / 310P / 910B3 / 910B4-1 等
device_id: 0
```

`chip` 同时决定：模型目录 `models/{chip}/`、基础镜像系列、镜像 tag、模型转换的 soc_version。

模型无需手动准备：仓库已自带全部 ONNX 源模型（`models/onnx/`），容器首次启动时自动按 `chip` 转成 OM 并存入 `models/{chip}/`，之后启动直接复用。

### 2. 构建镜像

```bash
bash build.sh
```

脚本读取 `config.yaml` 的 `chip`，自动选择基础镜像，构建出 `ascend-ocr:{chip}`。

### 3. 启动容器

```bash
CHIP=$(python -c "import yaml; print(yaml.safe_load(open('config.yaml', encoding='utf-8'))['chip'])")

docker run -d --restart unless-stopped \
    --name ascend-ocr \
    -p 13502:13502 \
    --ipc=host \
    --privileged=true \
    --device=/dev/davinci0 \
    --device=/dev/davinci_manager \
    --device=/dev/devmm_svm \
    --device=/dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v $(pwd)/config.yaml:/workspace/config.yaml \
    -v $(pwd)/models:/workspace/models \
    --shm-size=8g \
    ascend-ocr:$CHIP
```

要点：

- 镜像 tag 与 `config.yaml` 的 `chip` 一致，不能写死
- NPU 设备必须显式 `--device` 挂载；用第 N 块卡：`--device=/dev/davinci4:/dev/davinci0`（物理 4 号映射为容器 0 号）
- 缺 `.om` 时从 `models/onnx/` 自动转换（`-e CONVERT_MODELS=always|never` 控制），转换结果经挂载的 `models/` 目录持久化

## 接口列表

均为 `POST`，form-data 上传图片文件。

| 接口 | 说明 |
|------|------|
| `/api/ocr` | 全文识别（角度校正 + 检测 + 识别） |
| `/api/layout-ocr` | 版面分析（区域分类 + 区域内文本，表格区域含 HTML） |
| `/api/table-ocr` | 表格结构识别（单元格位置、文本、HTML） |
| `/api/print-or-hand` | 文本行印刷/手写分类 |
| `/api/rotate` | 大角度方向分类（返回需旋转角度 0/90/180/270） |
| `/api/detect` | 目标检测（印章、头像、二维码、条形码等 19 类） |
| `/api/seal` | 印章识别（定位印章 + 环形文字识别） |

### 调用示例

`/api/ocr`、`/api/layout-ocr`、`/api/table-ocr` 必填 `file_id` 和 `file`：

```bash
curl -X POST -F "file_id=test1" -F "file=@table.png" http://localhost:13502/api/ocr
```

响应：

```json
{
  "code": 0,
  "message": "ok",
  "data": {
    "file_id": "test1",
    "rotate": 0,
    "lines": [
      {"index": 1, "coords": [[100,50],[300,50],[300,80],[100,80]], "text": "你好世界", "score": 0.9876}
    ],
    "text": "你好世界"
  }
}
```

`/api/seal` 只需 `file`：

```bash
curl -X POST -F "file=@seal.png" http://localhost:13502/api/seal
```

响应 `data.contents[0]` 为印章列表，每项含 `boundingBox`、`probability` 和 `text`（环形文字及置信度）。

### 可选参数

| 参数 | 适用接口 | 说明 |
|------|----------|------|
| `use_rotate` | `/api/*` | 是否启用角度校正，默认用配置值 |
| `vis` | `/api/*` | 返回标注可视化图片（base64），默认 false |
| `score_threshold` | `/api/layout-ocr` | 版面区域最低置信度，默认 0.5 |

## 开源协议

本项目基于 MIT 协议开源，详见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。
