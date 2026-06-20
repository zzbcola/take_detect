"""
此模块负责处理视频流的接收。
"""
import cv2
import time
import logging
import queue
import threading
from shared_state import running, processing_active, status_info, status_lock, q, get_nowtime
import shared_state
from utils import send_stream_status

def Receive(camera_id, camera_url):
    """从相机地址获取视频流"""
    my_thread = threading.current_thread()
    logging.info(f"[{camera_id}] 启动接收线程，来源: {camera_url}")
    # 连接后初始化基础结构
    with status_lock:
        status_info['receivers'][camera_id] = shared_state.status_info['receivers'].get(camera_id, {})
    cap = None
    # 开始拉取视频流
    while shared_state.processing_active and running:
        try:
            # 检查是否需要暂停当前拉流线程
            with shared_state.status_lock:
                receiver_info = shared_state.status_info.get('receivers', {}).get(camera_id, {})
                if receiver_info.get('should_stop', False):
                    logging.info(f"收到停止信号，退出摄像头 [{camera_id}] 的接收线程")
                    break
            if cap is None or not cap.isOpened():
                logging.info(f'[{camera_id}] 尝试连接到 {camera_url}')
                cap = cv2.VideoCapture(camera_url)
                if not cap.isOpened():
                    logging.error(f'[{camera_id}] 无法打开视频流: {camera_url}')
                    with status_lock:
                        status_info['receivers'][camera_id]['status'] = f'error - cannot open {camera_url} stream'
                    # 在无法连接摄像头的时候向业主发送错误状态
                    try:
                        camera_ip = receiver_info.get('camera_ip', '')
                        cameraIndexCode = receiver_info.get('cameraIndexCode', '')
                        send_stream_status(
                            camera_id=camera_id,
                            camera_ip=camera_ip,
                            camera_url=camera_url,
                            cameraIndexCode=cameraIndexCode,
                            is_streaming_ok=False
                        )
                    except Exception as e:
                        logging.error(f"[{camera_id}] 发送错误状态时发生异常: {e}", exc_info=True)
                    
                    time.sleep(5) # 等待5秒重新连接
                    continue
                else:
                     logging.info(f'[{camera_id}] 连接成功: {camera_url}')
                     with status_lock:
                         status_info['receivers'][camera_id]['status'] = 'running'

            ret, frame = cap.read()
            if ret:
                if frame is None or frame.size == 0:
                    logging.warning(f"[{camera_id}] 捕获到的帧为空，跳过")
                    continue
                if q.full():
                    try:
                        q.get_nowait() # 队列满之后丢弃帧
                    except queue.Empty:
                        pass
                q.put({'frame': frame, 'camera_id': camera_id})
                with status_lock:
                    status_info['receivers'][camera_id]['last_update'] = get_nowtime()
                    if status_info['receivers'][camera_id]['status'] != 'running':
                         status_info['receivers'][camera_id]['status'] = 'running'
                time.sleep(0.02) # 减小cpu负载
            else:
                logging.warning(f'[{camera_id}] 无法从 {camera_url} 读取帧，将尝试重新连接')
                with status_lock:
                    status_info['receivers'][camera_id]['status'] = 'reconnecting'
                if cap:
                    cap.release()
                cap = None
                time.sleep(5)


        except Exception as e:
            logging.error(f"[{camera_id}] 接收线程发生错误: {e}", exc_info=True) # Added exc_info for better debugging
            with status_lock:
                 status_info['receivers'][camera_id]['status'] = f'error - exception: {e}'
            if cap:
                cap.release()
            cap = None
            time.sleep(5)
    # 停止拉取视频流
    if cap:
        cap.release()
    logging.info(f'[{camera_id}] 接收线程停止.')
    with status_lock:
         # 正常停止状态而不是错误导致不能拉流
        if camera_id in status_info['receivers']:
             status_info['receivers'][camera_id]['status'] = 'stopped'