# ascend-ocr

基于 Ascend NPU 的原生 OCR 引擎，支持全文识别、版面分析和表格结构识别，提供 REST API 服务（默认端口 13502）。

## 本地启动

前置条件：Ascend NPU + CANN Toolkit 已安装，`models/{chip}/` 下有转换好的 OM 模型。

```bash
# 安装依赖
pip install -r requirements.txt

# 修改 config.yaml 的 chip 为你的芯片型号（310 / 310P / 910B3 等）
# chip 决定从 models/{chip}/ 加载模型

# 启动服务
uvicorn api.app:app --host 0.0.0.0 --port 13502
```

## Docker 部署

### 1. 配置

编辑 `config.yaml`：

```yaml
chip: "310"      # 改成你的芯片型号
device_id: 0
```

如果没有 OM 模型，把 ONNX 源文件放到 `models/onnx/`，容器启动时会自动转换。

### 2. 构建镜像

```bash
bash build.sh
```

脚本读取 `config.yaml` 的 `chip`，自动选择基础镜像并构建 `ascend-ocr:{chip}`。

### 3. 启动容器

```bash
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
    ascend-ocr:310
```

要点：

- NPU 设备必须显式 `--device` 挂载，不挂载容器里没有 NPU 可用
- 用指定的第 N 块卡：`--device=/dev/davinci4:/dev/davinci0`（物理 4 号映射为容器 0 号）
- 容器启动时自动检查 `models/{chip}/`，缺 `.om` 会从 `models/onnx/` 自动转换（可用 `-e CONVERT_MODELS=always|never` 控制）
- `models/` 挂载到宿主机，转换结果不会因容器删除而丢失

## 接口调用

三个接口均为 `POST`，form-data 上传，必填参数：`file_id`（自定义标识）、`file`（图片文件）。

### 全文识别 `/api/ocr`

```bash
curl -X POST \
  -F "file_id=test1" \
  -F "file=@table.png" \
  http://localhost:13502/api/ocr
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
      {
        "index": 1,
        "coords": [[100, 50], [300, 50], [300, 80], [100, 80]],
        "text": "你好世界",
        "score": 0.9876
      }
    ],
    "text": "你好世界"
  }
}
```

### 版面分析 `/api/layout-ocr`

```bash
curl -X POST \
  -F "file_id=test1" \
  -F "file=@table.png" \
  http://localhost:13502/api/layout-ocr
```

响应中 `data.regions` 为版面区域列表，每个区域含 `class_name`（text/title/table/image 等）、`bbox`、`lines`（区域内文本行）；表格区域额外含 `html` 字段。

### 表格识别 `/api/table-ocr`

```bash
curl -X POST \
  -F "file_id=test1" \
  -F "file=@table.jpg" \
  http://localhost:13502/api/table-ocr
```

响应中 `data.tables` 为表格列表，每个表格含 `bbox`、`rows`、`cols`、`html`（完整 HTML）、`cells`（单元格及其行列位置、文本）；`data.outside_text` 为表格外文字。

### 可选参数

| 参数 | 说明 |
|------|------|
| `use_rotate` | 是否启用角度校正，默认用配置值 |
| `vis` | 是否返回标注可视化图片（base64），默认 false |
| `score_threshold` | 版面区域最低置信度（仅 layout-ocr），默认 0.5 |

## 开源协议

本项目基于 MIT 协议开源，详见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。
