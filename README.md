# 行人行为检测项目部署文档

本项目入口是 `main.py`。它的运行链路是：

`main.py -> 读取 config.yaml -> 加载 YOLO + PaddleVideo 推理模型 -> 启动 Flask API -> 接收摄像头配置 -> 拉流 / 检测 / 回调`

本文档只覆盖“启动检测服务”所需的最小部署步骤，不包含训练、导出等功能。

## 1. 部署步骤

### 1.1 创建环境

建议使用 Linux + Python 3.10。

```bash
conda create -n test_take python=3.10 -y
conda activate test_take
python -m pip install -U pip setuptools wheel
```

### 1.2 安装系统依赖

如果你在容器或精简系统里运行，先安装 OpenCV 运行时依赖，否则会报：

`ImportError: libGL.so.1: cannot open shared object file`

Ubuntu / Debian：

```bash
apt-get update
apt-get install -y libgl1 libglib2.0-0
```

如果你用的是桌面环境，也可以安装：

```bash
apt-get install -y libopencv-dev
```

容器环境优先使用 `opencv-python-headless`，不要同时装 `opencv-python` 和 `opencv-python-headless`。如果你已经被 `libGL.so.1` 卡住，直接切到 headless 版本最稳。

### 1.3 安装 Python 依赖

先装 PaddlePaddle，再装项目运行时依赖。

```bash
pip install paddlepaddle
pip install ultralytics
pip install -r requirements-runtime.txt
```

说明：

- `requirements-runtime.txt` 里包含 `pandas`、`tqdm`、`PyYAML`、`flask`、`requests`、`Pillow`、`scipy`、`scikit-image`、`decord`、`opencv-python-headless`
- 如果你处在容器里，优先保留 `opencv-python-headless`，不要再额外装 `opencv-python`
- `PaddleVideo` 原始 `requirements.txt` 里有 `av==8.0.3`、`decord`、`scipy` 等，但这条启动链路里并不需要把整个上游依赖全部装满

如果你的环境没把项目根目录放进模块搜索路径，请执行：

```bash
export PYTHONPATH=/app:$PYTHONPATH
```

### 1.4 放置模型文件

当前代码实际会读取下面这些路径：

| 模块 | 路径 |
| --- | --- |
| YOLO 权重 | `/app/app_test/checkpoints/yolo11s.pt` |
| 行为识别模型 | `/app/app_test/PaddleVideo/output/ppTSMv2_4_22/ppTSMv2.pdmodel` |
| 行为识别参数 | `/app/app_test/PaddleVideo/output/ppTSMv2_4_22/ppTSMv2.pdiparams` |
| 行为识别配置 | `/app/app_test/PaddleVideo/configs/recognition/pptsm/v2/pptsm_lcnet_k400_8frames_uniform.yaml` |

说明：

- `main.py` 里 YOLO 默认读取的是 `./checkpoints/yolo11s.pt`
- 行为识别模型必须同时有 `.pdmodel` 和 `.pdiparams`
- 启动前请保持在 `/app/app_test` 目录下执行，否则相对路径会失效

### 1.5 配置文件

检查 `/app/app_test/config.yaml`：

- `detection.face_detection.model_file` 指向 `./checkpoints/yolo11s.pt`
- `detection.behavior_detection.model_file` 指向 `PaddleVideo/output/ppTSMv2_4_22/ppTSMv2.pdmodel`
- `detection.behavior_detection.params_file` 指向 `PaddleVideo/output/ppTSMv2_4_22/ppTSMv2.pdiparams`
- `detection.behavior_detection.config_file` 指向 `PaddleVideo/configs/recognition/pptsm/v2/pptsm_lcnet_k400_8frames_uniform.yaml`
- `api_server.port` 默认是 `5030`
- `api_endpoint` 默认指向 `http://127.0.0.1:17024/api/cwms/person/detected`

注意：

- `main.py` 不会自动读取 `config.yaml` 里的 `camera` 列表作为实际运行配置
- 摄像头需要在服务启动后，通过 `/behavior_detect/confi` 接口下发
- 接口路径拼写就是 `confi`，不是 `config`
- 启动时如果看到 `av`、`paddlenlp`、`SimpleITK`、`lmdb`、`ppdet`、`moviepy`、`imageio`、`matplotlib`、`paddleslim`、`ffmpeg-python` 或 `nvidia.dali` 的警告，一般可以忽略，它们属于上游 PaddleVideo 的其他模型或训练分支，不是当前启动链路的必需项

## 2. 启动与验证

### 2.1 启动本地回调测试服务

先启动回调测试服务：

```bash
cd /app/app_test
python test.py
```

默认监听 `127.0.0.1:17024`。

### 2.2 启动主程序

```bash
cd /app/app_test
python main.py
```

### 2.3 检查是否启动成功

查看状态接口：

```bash
curl http://127.0.0.1:5030/behavior_detect/status
```

正常情况下会返回 `code: 200`。如果还没下发摄像头配置，`cameras` 可能为空，这是正常的。

### 2.4 下发摄像头配置并启动检测

使用下面的 JSON：

```bash
curl -X POST "http://127.0.0.1:5030/behavior_detect/confi" \
  -H "Content-Type: application/json" \
  -d '{
    "camera": {
      "cam1": {
        "ip": "173.16.26.70",
        "user": "admin",
        "password": "KaiTong666",
        "rtsp_path": "cam/realmonitor?channel=1&subtype=0&proto=Private3123",
        "cameraIndexCode": "12345678"
      }
    },
    "detection": {
      "interval": 10,
      "open_or_close": 1
    }
  }'
```

成功后，主程序会开始拉流并进入检测流程。

### 2.5 验证回调

查看本地回调服务是否收到数据：

```bash
curl http://127.0.0.1:17024/api/detection_records
```

只要 `main.py` 成功接收配置并开始拉流，就算部署成功；是否有人体不影响“启动成功”的判定。

### 2.6 常见报错

- `ImportError: libGL.so.1`
  - 安装 `libgl1 libglib2.0-0`
  - 如果当前装的是 `opencv-python`，请切换到 `opencv-python-headless`
- `ModuleNotFoundError: pandas`
  - 说明只装了 `main.py` 直接用到的包，没装 `PaddleVideo/tools/utils.py` 间接依赖
  - 运行 `pip install -r /app/app_test/requirements-runtime.txt`
- `ModuleNotFoundError: decord / Pillow / scipy / tqdm`
  - 同上，属于 `PaddleVideo` 推理链路的间接依赖

## 3. 程序结构

### 3.1 核心文件

| 文件 | 作用 |
| --- | --- |
| `main.py` | 主入口，加载配置、初始化模型、启动 API |
| `config_loader.py` | 读取 `config.yaml` |
| `model_loader.py` | 加载 YOLO 和 PaddleVideo 推理模型 |
| `api_server.py` | 提供状态查询和摄像头配置接口 |
| `video_streamer.py` | 拉取 RTSP 视频流 |
| `processing_pipeline.py` | 人体检测、行为识别、回调发送 |
| `behavior_detect.py` | YOLO 检测和行为识别前处理 |
| `utils.py` | 回调、重试、保存视频等工具函数 |
| `shared_state.py` | 全局状态、队列、线程引用 |
| `test.py` | 回调测试服务 |

### 3.2 依赖目录

| 目录 | 作用 |
| --- | --- |
| `checkpoints/` | YOLO 权重 |
| `PaddleVideo/` | PaddleVideo 推理代码和行为识别模型 |

### 3.3 当前启动链路依赖

实际启动主程序时，至少要有这些 Python 包：

- `paddlepaddle`
- `ultralytics`
- `flask`
- `requests`
- `numpy`
- `pandas`
- `tqdm`
- `PyYAML`
- `Pillow`
- `scipy`
- `scikit-image`
- `decord`
- `opencv-python-headless` 或 `opencv-python`

另外，容器里通常还需要：

- `libgl1`
- `libglib2.0-0`

## 4. 说明

如果你是第一次部署，建议按顺序执行：

1. 创建 `test_take` 环境
2. 安装系统依赖
3. 安装 Python 依赖
4. 放好模型文件
5. 启动 `test.py`
6. 启动 `main.py`
7. `curl /behavior_detect/status`
8. `curl /behavior_detect/confi`

按这个顺序走，一般就能完成部署。
