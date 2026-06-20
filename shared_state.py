"""
此模块用于管理全局共享状态、变量和一些通用工具函数。
"""
import queue
import logging
from threading import Lock
from datetime import datetime

# 全局队列
q = queue.Queue(maxsize=500)

# 全局运行控制标志
running = True
processing_active = False # 用于控制处理线程（如Display）是否应该主动工作

# 全局状态锁
status_lock = Lock()

# 全局状态信息
status_info = {
    'receivers': {},         # 各个视频流接收器的状态
    'processing_status': {}, # 行为检测等处理流程的状态
    'configuration': None    # 存储加载的配置信息
}

# 当前加载的配置内容
current_config = {}

# 模型相关全局变量 (将在主程序或专门的模块中初始化)
detect_face_model = None
behavior_cfg = None
predictor = None

# API端点 (将在主程序或专门的模块中初始化)
api_endpoint = None

# 线程引用
receive_threads = {} 
display_thread = None

def get_nowtime():
    """获取当前格式化时间字符串"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# 日志记录器配置 (可以考虑移至更专门的日志配置模块，但为简化暂时放此)
logger = logging.getLogger()
# 防止重复添加handler
if not logger.handlers:
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)