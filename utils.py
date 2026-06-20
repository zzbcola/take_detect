"""
此模块包含各种辅助工具函数。
"""
import signal
import time
import logging
import os
import requests 
import cv2
import threading

# Import shared_state directly to modify its variables
import shared_state 
# No need to import individual variables if modifying shared_state.variable_name

pending_detection_infos = []
pending_lock = threading.Lock()

def signal_handler(sig, frame):
    """处理Ctrl+C或SIGTERM信号，优雅地停止程序"""
    print(f'\n检测到信号 {sig}, 正在停止程序...')
    shared_state.processing_active = False 
    shared_state.running = False 
    # The main loop in get_video.py will handle cleanup and exit timing.

def setup_signal_handler():
    """注册信号处理器"""
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler) # Handle SIGTERM for graceful shutdown

def send_detection_info(camera_id, alarmType, camera_ip, camera_url, start_time, end_time, cameraIndexCode):
    """发送检测结果到指定的URL"""
    try:
        pay_load = {
            'camera_id': camera_id,
            'alarmType': alarmType,
            'start_time': start_time,
            'end_time': end_time,
            'camera_url': camera_url,
            'camera_ip': camera_ip,
            'cameraIndexCode': cameraIndexCode
        }
        
        # Directly use api_endpoint from shared_state, which is populated by load_config
        effective_api_endpoint = shared_state.api_endpoint 
        
        if effective_api_endpoint is None:
            # Fallback logic if shared_state.api_endpoint wasn't set (should not happen if config is loaded)
            logging.warning(f"[{camera_id}] API端点未在shared_state中配置。尝试从current_config回退。")
            if shared_state.current_config:
                effective_api_endpoint = shared_state.current_config.get('api_endpoint')
                if not effective_api_endpoint:
                    effective_api_endpoint = shared_state.current_config.get('api_server', {}).get('target_url')
        
        if effective_api_endpoint is None:
            logging.error(f"[{camera_id}] 发送API的目标地址为空，请检查配置。检测信息未发送。")
            return False

        logging.info(f"[{camera_id}] 正在发送检测信息到API: {effective_api_endpoint}，数据: {pay_load}")
        # Add a timeout to the request
        response = requests.post(effective_api_endpoint, json=pay_load, timeout=10) # 10 seconds timeout
        
        response.raise_for_status() # Raises an HTTPError for bad responses (4XX or 5XX)

        resp_data = response.json() # Assuming server always returns JSON
        if resp_data.get("resp_code") == 0:
            logging.info(f"[{camera_id}] 检测信息发送成功: {resp_data.get('resp_msg')}")
            return True
        else:
            logging.warning(f"[{camera_id}] API返回错误，检测信息发送失败: {resp_data}")
            # 将没有发送的信息放入列表内
            with pending_lock:
                pending_detection_infos.append(pay_load)
            return False

    # except requests.exceptions.HTTPError as http_err:
    #     logging.error(f"[{camera_id}] API请求发生HTTP错误: {http_err} - 响应: {http_err.response.text if http_err.response else 'N/A'}", exc_info=True)
    #     return False
    # except requests.exceptions.ConnectionError as conn_err:
    #     logging.error(f"[{camera_id}] API请求发生连接错误: {conn_err}", exc_info=True)
    #     return False
    # except requests.exceptions.Timeout as timeout_err:
    #     logging.error(f"[{camera_id}] API请求超时: {timeout_err}", exc_info=True)
    #     return False
    # except requests.exceptions.JSONDecodeError as json_err:
    #     logging.error(f"[{camera_id}] API响应不是有效的JSON: {json_err} - 原始响应: {response.text if 'response' in locals() else 'N/A'}", exc_info=True)
    #     return False
    # except requests.exceptions.RequestException as req_err: # Catch other requests-related errors
    #     logging.error(f"[{camera_id}] 发送检测信息时发生网络请求错误: {req_err}", exc_info=True)
    #     return False
    except Exception as e: # Catch any other unexpected errors
        logging.error(f"[{camera_id}] 发送检测信息时发生错误: {e}", exc_info=True)
        with pending_lock:
            pending_detection_infos.append(pay_load)
        return False

def retry_pending_detection_infos():
    '''每隔一段时间重新发送未发送的信息'''
    while True:
        time.sleep(60)
        with pending_lock:
            if not pending_detection_infos:
                continue
            info_to_process = pending_detection_infos.copy()  
        logging.info(f"未发送的信息: {pending_detection_infos}，正在尝试重试发送检测信息")
        successfully_sent = []
        for info in info_to_process:
            try:
                if send_payload(info):
                    successfully_sent.append(info)
            except Exception as e:
                logging.error(f"重试发送检测信息时发生未知错误: {e}", exc_info=True)
            if successfully_sent:
                with pending_lock:
                    for info in successfully_sent:
                        if info in pending_detection_infos:
                            pending_detection_infos.remove(info)

def send_payload(payload):
    '''重新发送信息'''
    effective_api_endpoint = shared_state.api_endpoint 
    if effective_api_endpoint is None:
        # Fallback logic if shared_state.api_endpoint wasn't set (should not happen if config is loaded)
        logging.warning(f"API端点未在shared_state中配置。尝试从current_config回退。")
        if shared_state.current_config:
            effective_api_endpoint = shared_state.current_config.get('api_endpoint')
            if not effective_api_endpoint:
                effective_api_endpoint = shared_state.current_config.get('api_server', {}).get('target_url')
        if effective_api_endpoint is None:
            logging.error(f"[{payload.get('camera_id')}] 发送API的目标地址为空，请检查配置。检测信息未发送。")
            return False
    response = requests.post(effective_api_endpoint, json=payload, timeout=10)
    response.raise_for_status()
    resp_data = response.json()
    if resp_data.get("resp_code") == 0:
        logging.info(f"[{payload.get('camera_id')}] 检测信息发送成功: {resp_data.get('resp_msg')}")
        return True
    else:
        logging.warning(f"[{payload.get('camera_id')}] API返回错误，检测信息发送失败: {resp_data}")
        return False

def send_stream_status(camera_id, camera_ip, camera_url, cameraIndexCode, is_streaming_ok):
    '''发送当前摄像头的取流状态'''
    current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    if is_streaming_ok:
        alarmType = 'DETECTED'
    else:
        alarmType = 'ERROR'
    return send_detection_info(
        camera_id=camera_id,
        alarmType=alarmType,
        camera_ip=camera_ip,
        camera_url=camera_url,
        start_time=current_time,
        end_time=current_time,
        cameraIndexCode=cameraIndexCode
    )

def save_video(save_frames_list):
    height, width = save_frames_list[0].shape[:2]
    # 设置视频保存路径
    save_path = f'./video_save/{time.strftime("%Y%m%d_%H%M%S")}.mp4'
    # 设置视频编码器和参数
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(save_path, fourcc, 25.0, (width, height))
    # 将帧写入视频文件
    for frame in save_frames_list:
        out.write(frame)
    # 释放视频写入器
    out.release()
    print(f'视频已保存到: {save_path}')
