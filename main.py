import os
import time
import signal
import logging
from threading import Thread

from shared_state import (
    running, current_config, 
    api_endpoint as global_api_endpoint
)
import shared_state 

from config_loader import load_config
from utils import setup_signal_handler, retry_pending_detection_infos
from api_server import app as flask_app, stop_processing
from model_loader import initialize_models 


def run_flask_server(app, port):
    """Runs the Flask development server."""
    try:
        logging.info(f"启动 Flask 服务在 http://0.0.0.0:{port}")
        app.run(host='0.0.0.0', port=port, debug=False, use_reloader=False)
    except Exception as e:
        logging.error(f'无法启动 Flask 服务: {e}', exc_info=True)
        shared_state.running = False


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
        force=True
    )
    logging.info("Main: 日志已在 __main__ 中配置 (INFO 级别)。") # 测试日志
    setup_signal_handler() # 设置信号器便于中断
    
    # 加载配置文件
    if not load_config('config.yaml'):
        logging.error("Main: 无法加载配置，程序退出。")
        exit(1)
    
    # 加载人物识别和行为识别模型
    if not initialize_models():
        logging.error("Main: 模型初始化失败，程序退出。")
        shared_state.running = False # 终止信号

    flask_port = shared_state.current_config.get('api_server', {}).get('port', 5001)
    flask_thread = None 
    
    # 启动信息发送重试线程
    retry_thread = Thread(target=retry_pending_detection_infos, daemon=True)
    retry_thread.start()
    logging.info("启动信息发送重试线程")

    # 启动flask线程
    if shared_state.running:
        flask_thread = Thread(target=run_flask_server, args=(flask_app, flask_port,), daemon=True)
        flask_thread.start()
    else:
         logging.info("Main: 由于初始化错误，Flask 服务未启动。")

    logging.info("主程序已启动，等待配置请求或终止信号...")
    try:
        while shared_state.running:
            if flask_thread and not flask_thread.is_alive():
                 logging.error("Main: Flask 线程意外终止！停止主程序。")
                 shared_state.running = False # Trigger shutdown
                 break 
            time.sleep(1)
    except KeyboardInterrupt:
        logging.info("Main: 检测到 KeyboardInterrupt，开始关闭...")
        # Signal handler (signal_handler in utils.py) should have already set shared_state.running to False.
        # If not, ensure it's set here.
        shared_state.running = False
    except Exception as e:
         logging.error(f"Main: 主线程发生未捕获的异常: {e}", exc_info=True)
         shared_state.running = False

    logging.info("Main: 开始最终清理...")

    stop_processing() 

    if flask_thread and flask_thread.is_alive():
        logging.info("Main: 等待 Flask 线程关闭 (通常由主程序退出自动处理 daemon 线程)...")

    time.sleep(1) 
    logging.info("主程序结束。")
