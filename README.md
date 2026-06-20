# 行人行为检测项目部署文档

本项目用于拉取摄像头 RTSP 视频流，先做人形/行人检测，再调用 PaddleVideo 的行为识别模型完成取物行为判断，最后把结果回调到指定接口。程序入口是 `main.py`。

运行流程可以概括为：

`main.py -> 读取 config.yaml -> 加载 YOLO + PaddleVideo 模型 -> 启动 Flask API -> 接收摄像头配置 -> 拉流/检测/回调`

## 1. 部署步骤

### 1.1 创建运行环境

建议使用 Linux + Python 3.10 环境部署。

```bash
conda create -n take_detect python=3.10 -y
conda activate take_detect
python -m pip install -U pip setuptools wheel
```

如果你不使用 Conda，也可以用 `venv`，但必须确保 `python`、`pip` 和 OpenCV / PaddlePaddle 版本兼容。

### 1.2 安装依赖

先安装 PaddlePaddle。CPU/GPU 版本请按飞桨官方文档选择与你机器匹配的安装包。

```bash
# CPU 版本示例
pip install paddlepaddle

# GPU 版本请按 CUDA 版本选择 paddlepaddle-gpu
```

然后安装项目依赖。实际测试中，本项目运行时使用稳定版 `ultralytics` 即可，不建议直接安装仓库里的 `ultralytics_pro` editable 版本；PaddleVideo 侧只补充当前流程真正需要的推理依赖。

```bash
cd /app
pip install ultralytics
pip install flask requests decord==0.4.2 scikit-image
```

如果你的环境没有把项目根目录加入 `PYTHONPATH`，请始终在 `/app` 根目录启动程序，或者显式设置：

```bash
export PYTHONPATH=/app:$PYTHONPATH
```

### 1.3 放置模型文件

当前代码默认读取下面这些路径，请保持目录结构不变，或者同步修改 `config.yaml`。

| 模块 | 默认路径 | 说明 |
| --- | --- | --- |
| YOLO 人体检测模型 | `./ultralytics_pro/checkpoints/yolo11s.pt` | `model_loader.py` 直接读取 |
| 行为识别模型文件 | `PaddleVideo/output/ppTSMv2_4_22/ppTSMv2.pdmodel` | Paddle Inference 模型 |
| 行为识别参数文件 | `PaddleVideo/output/ppTSMv2_4_22/ppTSMv2.pdiparams` | Paddle Inference 参数 |
| 行为识别配置文件 | `PaddleVideo/configs/recognition/pptsm/v2/pptsm_lcnet_k400_8frames_uniform.yaml` | 行为识别预处理与网络配置 |

补充说明：

- 当前 `config.yaml` 里 `detection.face_detection.model_file` 和 `detection.behavior_detection.*` 必须都能找到，否则 `main.py` 会在模型初始化阶段退出。
- `PaddleVideo/output/ppTSMv2_4_22/` 这组文件是当前默认使用的行为识别模型。
- 仓库根目录下还有 `./checkpoints/yolo11s.pt` 和 `./checkpoints/yolo11l.pt` 备用权重，但默认配置并没有指向它们。

### 1.4 修改配置文件

启动前请检查根目录 `config.yaml`：

- `detection.face_detection.model_file` 指向可用的 YOLO 权重。
- `detection.behavior_detection.model_file` 和 `params_file` 指向可用的 Paddle 模型文件。
- `detection.behavior_detection.config_file` 指向对应的 PaddleVideo 配置。
- `api_server.port` 是本服务监听端口，默认 `7023`。
- `api_endpoint` 是检测结果回调地址，默认指向本地测试服务 `http://127.0.0.1:7024/api/cwms/person/detected`。
- 如果 `7023` 已经被其他进程占用，请先把这里改成一个空闲端口，再启动 `main.py`，后续 `curl` 也要同步改成相同端口。

注意：

> 当前代码不会把 `config.yaml` 里的 `camera` 列表自动当作运行配置使用。摄像头需要在服务启动后，通过接口 `/behavior_detect/confi` 以 JSON 方式下发。

补充说明：

- `PaddleVideo/requirements.txt` 里的 `av==8.0.3` 在 Python 3.10 环境里可能会走源码编译并失败，而当前这条启动链路并不依赖它，所以可以直接跳过。
- 启动时如果看到 `No module named 'av'`、`paddlenlp`、`SimpleITK`、`lmdb` 或 `ppdet` 的 warning，可以忽略，它们对应的是未使用到的 PaddleVideo 其他模型分支。

如果你使用自己的回调服务，请把 `api_endpoint` 改成你的服务地址。修改后需要重启 `main.py`。

## 2. 启动与验证

### 2.1 启动本地回调测试服务

`test.py` 是本地回调模拟服务，用来验证检测结果是否成功上报。默认监听 `7024` 端口。

```bash
cd /app
python test.py
```

### 2.2 启动主程序

```bash
cd /app
python main.py
```

程序启动后会：

1. 读取 `config.yaml`
2. 加载 YOLO 人体检测模型
3. 加载 PaddleVideo 行为识别模型
4. 启动 Flask 服务，默认监听 `7023`

如果要显式使用 GPU，可通过 `behavior_detect.py` 的参数入口传递 `--use_gpu true` 等参数，但请注意当前代码里 YOLO 人体检测仍默认走 CPU。
如果你在第 1 步修改了 `api_server.port`，这里的状态接口和后续 `curl` 也要使用同一个端口。

### 2.3 检查服务是否启动成功

先访问状态接口：

```bash
curl http://127.0.0.1:7023/behavior_detect/status
```

成功时应返回 `code: 200`，并且 `configuration_loaded` 为 `true`。此时如果还没有下发摄像头配置，`cameras` 可能是空的，这是正常现象。

### 2.4 下发摄像头配置并启动检测

配置接口是 `/behavior_detect/confi`，注意代码里就是这个拼写。

接口要求：

- `camera` 必须是字典，不是列表
- 每个摄像头至少包含 `ip`、`rtsp_path`、`cameraIndexCode`
- `detection` 必须包含 `interval` 和 `open_or_close`

示例：

```bash
curl -X POST "http://127.0.0.1:7023/behavior_detect/confi" \
  -H "Content-Type: application/json" \
  -d '{
    "camera": {
      "cam01": {
        "ip": "192.168.1.10",
        "rtsp_path": "cam/realmonitor?channel=1&subtype=0&proto=Private3",
        "cameraIndexCode": "CAM001",
        "user": "admin",
        "password": "123456"
      }
    },
    "detection": {
      "interval": 10,
      "open_or_close": 1,
      "seconds_to_capture": 5
    }
  }'
```

说明：

- `rtsp_path` 不要再写 `rtsp://` 前缀，程序会自动拼接。
- 建议填写有效的 `user` 和 `password`，因为当前实现会统一生成 `rtsp://{user}:{password}@{ip}/{rtsp_path}`。
- `interval` 是人体检测间隔，单位秒。
- `seconds_to_capture` 是检测到人之后抓取行为分析视频的时长，单位秒，可选，未传则走默认值。

### 2.5 验证检测链路

如果配置下发成功，`/behavior_detect/status` 会显示摄像头状态，通常会看到：

- `status` 从 `initializing` 变为 `running`
- `detect_enabled` 为 `true`
- `processing_info` 中出现对应摄像头的处理状态

如果使用本地 `test.py` 作为回调服务，可以再查看收到的检测记录：

```bash
curl http://127.0.0.1:7024/api/detection_records
```

当程序检测到目标行为时，会向 `api_endpoint` 发送 POST 请求。回调服务需要返回类似下面的 JSON：

```json
{"resp_code": 0, "resp_msg": "检测信息接收成功"}
```

如果返回非 0，程序会把该条记录放入重试队列，稍后自动重发。

### 2.6 停止程序

直接在终端按 `Ctrl+C` 即可。主线程会尝试优雅关闭拉流线程、处理线程和 Flask 服务。

## 3. 程序结构

核心数据流：

`RTSP 拉流 -> 视频帧队列 -> 人体检测 -> 行为识别 -> 回调上报`

项目根目录下和部署相关的关键文件如下：

| 路径 | 作用 |
| --- | --- |
| `main.py` | 程序入口，负责加载配置、初始化模型、启动 Flask 和后台线程 |
| `config_loader.py` | 读取 `config.yaml` 并写入全局配置 |
| `model_loader.py` | 加载 YOLO 人体检测模型和 PaddleVideo 行为识别推理器 |
| `api_server.py` | Flask 接口，提供状态查询和摄像头配置下发 |
| `video_streamer.py` | 负责 RTSP 拉流，把帧放入全局队列 |
| `processing_pipeline.py` | 从队列取帧，做人形检测、行为识别和结果上报 |
| `behavior_detect.py` | 行为识别前处理、推理和人体检测封装 |
| `utils.py` | 回调发送、失败重试、视频保存等辅助函数 |
| `shared_state.py` | 全局共享状态、队列、线程引用和状态字典 |
| `config.yaml` | 启动配置，主要包含模型路径、端口和回调地址 |
| `test.py` | 本地回调测试服务，用于验证行为检测结果上报 |
| `checkpoints/` | YOLO 权重备份目录 |
| `ultralytics_pro/` | 本地 `ultralytics` 源码与权重目录，当前部署建议以 pip 安装的 `ultralytics` 为准 |
| `PaddleVideo/` | PaddleVideo 推理代码、配置和行为识别模型目录 |

`PaddleVideo/` 下和本项目最相关的是：

- `PaddleVideo/tools/predict.py`：创建 Paddle Inference predictor
- `PaddleVideo/configs/recognition/pptsm/v2/`：行为识别模型配置
- `PaddleVideo/output/ppTSMv2_4_22/`：默认行为识别模型文件

如果你后续要继续做二次部署，建议优先确认这三件事：

1. `main.py` 能在当前工作目录直接找到 `config.yaml`
2. `ultralytics` 使用的是 pip 安装的稳定版，而不是本地 editable 版
3. `PaddleVideo/output/ppTSMv2_4_22/` 里的模型文件路径与 `config.yaml` 完全一致
