"""
此模块负责提供Flask API接口服务。
"""
from flask import Flask, jsonify, request
from datetime import datetime
import logging
import copy
import time
import queue # For q.empty() in stop_processing
from threading import Thread
from flask.logging import default_handler
import yaml

# Import from shared modules
from shared_state import (
    status_info, status_lock, current_config, get_nowtime,
    q, processing_active as global_processing_active, # Alias to avoid confusion
    receive_threads as global_receive_threads,       # Alias
    display_thread as global_display_thread,         # Alias
    running as global_running
)
import shared_state # Required to modify variables in shared_state module directly

# Import functions that will be called by start_processing
from video_streamer import Receive
from processing_pipeline import Display

app = Flask(__name__)
app.logger.removeHandler(default_handler)
@app.route('/behavior_detect/status', methods=['GET'])
def get_status_api():
    """获取相关状态"""
    try:
        with status_lock:
            # 深拷贝以避免在迭代时修改原始数据
            current_status_snapshot = copy.deepcopy(status_info)

        cameras_list = []
        if 'receivers' in current_status_snapshot:
            for cam_id, receiver_info in current_status_snapshot['receivers'].items():
                last_update_val = receiver_info.get('last_update')
                formatted_update_time = 'N/A'
                if isinstance(last_update_val, (int, float)):
                    try:
                        dt_object = datetime.fromtimestamp(last_update_val)
                        formatted_update_time = dt_object.strftime('%Y-%m-%d %H:%M:%S')
                    except Exception: 
                        formatted_update_time = str(last_update_val) 
                elif isinstance(last_update_val, str):
                    formatted_update_time = last_update_val
                
                camera_data = {
                    "camera_id": cam_id,
                    "last_update": formatted_update_time,
                    "status": receiver_info.get('status', 'unknown'),
                    "url": receiver_info.get('url', None),
                    "detect_enabled": receiver_info.get('detect_enable', False) # Include detection enabled status
                }
                cameras_list.append(camera_data)
        
        processing_details = {}
        if 'processing_status' in current_status_snapshot:
            # Handle both dict and string for processing_status
            if isinstance(current_status_snapshot['processing_status'], str):
                 processing_details['global'] = current_status_snapshot['processing_status']
            elif isinstance(current_status_snapshot['processing_status'], dict):
                for cam_id_or_global, proc_info in current_status_snapshot['processing_status'].items():
                    if isinstance(proc_info, dict): 
                        processing_details[cam_id_or_global] = {
                            'cam': proc_info.get('cam', 'unknown'),
                            'status': proc_info.get('status', 'unknown'),
                            'last_event': proc_info.get('last_event', None),
                            'detect_status': proc_info.get('detect_status', ''),
                            'last_time_update': proc_info.get('last_time_update', {'start_time': '', 'end_time': ''})
                        }
                    else: 
                        processing_details[cam_id_or_global] = proc_info
            else: # Fallback for unexpected type
                processing_details['global'] = 'unknown format for processing_status'


        response_data = {
            'code': 200,
            'message': '成功',
            'data': {
                'cameras': cameras_list,
                'processing_info': processing_details,
                'system_time': get_nowtime(), # Use shared_state.get_nowtime
                'configuration_loaded': current_status_snapshot.get('configuration') is not None
            }
        }
        return jsonify(response_data)

    except Exception as e:
        logging.error(f"获取状态API出错: {e}", exc_info=True)
        return jsonify({'code': 400, 'message': f'获取状态失败: {str(e)}'}), 500

def stop_processing():
    """关闭所有处理线程。"""
    logging.info("API服务器：开始停止处理线程...")
    with status_lock:
        if not shared_state.processing_active and \
           not shared_state.receive_threads and \
           (shared_state.display_thread is None or not shared_state.display_thread.is_alive()):
            logging.info("API服务器：处理线程已经停止.")
            return

        shared_state.processing_active = False 

        while not shared_state.q.empty(): # Use shared_state.q
            try:
                shared_state.q.get_nowait()
            except queue.Empty:
                break
    
    if shared_state.display_thread and shared_state.display_thread.is_alive():
        logging.info("API服务器：等待 Display 线程停止...")
        shared_state.display_thread.join(timeout=5)
        if shared_state.display_thread.is_alive():
            logging.warning("API服务器：Display 线程未在超时内停止.")
    shared_state.display_thread = None 

    threads_to_join = list(shared_state.receive_threads.items()) 
    shared_state.receive_threads.clear() 

    for cam_id, thread in threads_to_join: 
         if thread.is_alive():
             logging.info(f"API服务器：等待 Receive 线程 [{cam_id}] 停止...")
             thread.join(timeout=5) 
             if thread.is_alive():
                 logging.warning(f"API服务器：Receive 线程 [{cam_id}] 未在超时内停止.")

    with status_lock:
        for cam_id_key in list(shared_state.status_info.get('receivers', {}).keys()): # Iterate over keys copy
             if cam_id_key in shared_state.status_info['receivers']:
                 shared_state.status_info['receivers'][cam_id_key]['status'] = 'stopped'
                 shared_state.status_info['receivers'][cam_id_key]['detect_enable'] = False
        shared_state.status_info.setdefault('processing_status', {}).clear() # Clear processing status
        shared_state.status_info['configuration'] = None # Indicate no active configuration

    logging.info("API服务器：所有处理线程已停止.")


def start_processing(config_data_arg): 
    """根据提供的配置启动或更新拉流和行为检测的线程。"""
    
    # config_data_arg 为客户传入的所有参数包括detection和camera两部分
    target_detect_state = bool(config_data_arg.get('detection', {}).get('open_or_close', 0))
    requested_cameras = config_data_arg.get('camera', {})

    with open('config.yaml', 'r', encoding='utf-8') as file:
        config=yaml.safe_load(file)
    api_endpoint = config['api_endpoint']
    
    logging.info(f"API服务器：处理配置请求。目标检测状态={target_detect_state}，涉及摄像头={list(requested_cameras.keys())}")
    
    cameras_updated = []
    cameras_started = []
    
    if requested_cameras or target_detect_state:
        if not shared_state.processing_active:
            logging.info("API服务器：配置请求包含摄像头或启用检测，激活 processing_active=True")
            shared_state.processing_active = True
    
    for cam_id, cam_info in requested_cameras.items():
        required_cam_fields = ['ip', 'rtsp_path', 'cameraIndexCode'] # camera中每个摄像头都必须有这些字段
        if not all(field in cam_info for field in required_cam_fields):
            logging.warning(f"API服务器：跳过摄像头 [{cam_id}]，配置信息不完整 (需要: {required_cam_fields}).")
            continue
        # 视频流格式

        cam_info['user'] = cam_info.get('user', '') # 确保user存在
        cam_info['password'] = cam_info.get('password', '') # 确保password存在
        rtsp_url = f"rtsp://{cam_info['user']}:{cam_info['password']}@{cam_info['ip']}/{cam_info['rtsp_path']}"
        
        # 启动拉取视频流进程
        with status_lock: 
            # 针对之前已经启动过的摄像头进行更新
            if cam_id in shared_state.receive_threads and shared_state.receive_threads[cam_id].is_alive():
                logging.info(f"API服务器：摄像头 [{cam_id}] 已在运行。更新其检测状态为: {target_detect_state}.")
                receiver_s_info = shared_state.status_info.get('receivers', {}).get(cam_id)
                if receiver_s_info:
                    receiver_s_info['detect_enable'] = target_detect_state # 更新检测状态
                    receiver_s_info['last_update'] = get_nowtime() # 更新时间
                    if receiver_s_info['url'] != rtsp_url: # 更新url流地址
                        # 关闭原取流线程
                        logging.info(f"API服务器：摄像头 [{cam_id}] URL已更改，关闭旧线程")
                        old_thread = shared_state.receive_threads.get(cam_id)
                        if old_thread and old_thread.is_alive():
                            receiver_s_info['should_stop'] = True # 暂停拉流标志
                            del shared_state.receive_threads[cam_id]

                        if old_thread and old_thread.is_alive:
                            logging.info(f"API服务器：等待摄像头 [{cam_id}] 旧线程停止...")
                            old_thread.join(timeout=5)
                            if old_thread.is_alive():
                                logging.warning(f"API服务器：摄像头 [{cam_id}] 旧线程未在超时内停止")
                            else:
                                logging.info(f"API服务器：摄像头 [{cam_id}] 旧线程已成功停止")
                        # 启动新的取流取流线程
                        receiver_s_info['url'] = rtsp_url
                        receiver_s_info['status'] = 'initializing'
                        receiver_s_info['last_update'] = get_nowtime()
                        receiver_s_info['detect_enable'] = target_detect_state
                        receiver_s_info['should_stop'] = False # 重置停止标志
                        
                        logging.info(f"API服务器：为摄像头 [{cam_id}] 启动新的接收线程，新URL: {rtsp_url}")
                        new_thread = Thread(target=Receive, args=(cam_id, rtsp_url), daemon=True)
                        shared_state.receive_threads[cam_id] = new_thread
                        new_thread.start()
                        cameras_updated.append(cam_id)
                        if new_thread and new_thread.is_alive():
                            logging.warning(f"API服务器：摄像头 [{cam_id}] 的 URL 已更改。并重启线程")
                    else:
                        cameras_updated.append(cam_id)
            # 摄像头拉流线程不存在则启动线程
            else:
                logging.info(f"API服务器：为摄像头 [{cam_id}] ({rtsp_url}) 启动新的接收线程。检测状态: {target_detect_state}")
                # 初始化status_info中的receivers
                shared_state.status_info.setdefault('receivers', {})[cam_id] = {
                    'id': cam_id, 
                    'cameraIndexCode':cam_info['cameraIndexCode'],  # 新增摄像头唯一识别码
                    'camera_ip': cam_info['ip'],
                    'url': rtsp_url, 
                    'status': 'initializing',
                    'detect_enable': target_detect_state, 'last_update': get_nowtime()
                }
                if not shared_state.processing_active: 
                    shared_state.processing_active = True
                    logging.info("API服务器：为新线程激活 processing_active=True。")

                thread = Thread(target=Receive, args=(cam_id, rtsp_url), daemon=True)
                shared_state.receive_threads[cam_id] = thread
                thread.start()
                cameras_started.append(cam_id)

    any_camera_needs_detection = False
    with status_lock: 
        for cam_id_iter in list(shared_state.status_info.get('receivers', {}).keys()):
            # 获取摄像头的状态信息
            receiver_s = shared_state.status_info['receivers'].get(cam_id_iter)
            # 检查要求的检测状态是否为True
            if receiver_s and receiver_s.get('detect_enable', False):
                # 如果任意摄像头拉流线程正常运转并记录，检测信号为True
                if (cam_id_iter in shared_state.receive_threads and shared_state.receive_threads[cam_id_iter].is_alive()) or \
                   (cam_id_iter in cameras_started):
                    any_camera_needs_detection = True
                    break

    # 启动行为检测线程
    '''
    行为检测线程是针对所有摄像头的检测线程，因此只要有一个摄像头开启的行为检测线程any_camera_needs_detection就必须为True
    否则会导致其他需要摄像头行为检测崩溃。
    假设单个摄像头不进行行为检测，只能通过修改display方法中跳过相关摄像头检测行为来进行。
    '''
    if any_camera_needs_detection:
        if shared_state.display_thread is None or not shared_state.display_thread.is_alive():
            logging.info('API服务器：启动行为检测 (Display) 线程.')
            if not shared_state.processing_active: 
                shared_state.processing_active = True
            shared_state.api_endpoint = api_endpoint
            shared_state.display_thread = Thread(target=Display, daemon=True)
            shared_state.display_thread.start()
        else:
            logging.info('API服务器：行为检测 (Display) 线程已在运行.')
            if not shared_state.processing_active: # Corrective
                 shared_state.processing_active = True
    else: 
        logging.info('API服务器：没有摄像头需要行为检测。Display线程（如果正在运行）应变为空闲或自行停止。')
        if not requested_cameras and shared_state.display_thread is not None and shared_state.display_thread.is_alive():
            logging.info("API服务器：没有请求的摄像头，但Display线程仍在运行。依赖其内部逻辑停止。")

    message = f"配置更新完成。启动的摄像头: {cameras_started}, 更新的摄像头: {cameras_updated}. " \
              f"行为检测功能根据请求和摄像头状态设置为 {'启用' if any_camera_needs_detection else '禁用'}."
    
    # 检查检测线程是否启动成功
    if any_camera_needs_detection and (shared_state.display_thread is None or not shared_state.display_thread.is_alive()):
        # This is a race condition check, thread might be starting.
        logging.warning("API服务器：尝试启动Display线程，但它可能尚未完全激活。")
        # message += " 注意：行为检测线程可能仍在初始化。" # Append to message

    return {"success": True, "message": message}


@app.route('/behavior_detect/confi', methods=['POST'])
def configure_processing_route():
    '''接受摄像头信息并且返回'''
    data = request.get_json()
    if not data:
        return jsonify({"code": 400, "message": "Configuration applied, but no valid cameras found to start processing.错误请求: 未收到JSON数据。"}), 400

    if 'camera' not in data or not isinstance(data['camera'], dict):
         return jsonify({"code": 400, "message": "Configuration applied, but no valid cameras found to start processing.错误请求: 缺少或无效的 'camera' 对象。"}), 400
    if 'detection' not in data or not isinstance(data['detection'], dict):
         return jsonify({"code": 400, "message": "Configuration applied, but no valid cameras found to start processing.错误请求: 缺少或无效的 'detection' 对象。"}), 400

    detection_cfg = data['detection']
    required_detection_fields = ['interval', 'open_or_close'] # 必须的detection传参
    for field in required_detection_fields:
        if field not in detection_cfg:
             return jsonify({"code": 400, "message": f"Configuration applied, but no valid cameras found to start processing·.错误请求: 'detection' 对象中缺少 '{field}'。"}), 400
        if field == 'interval' and not isinstance(detection_cfg[field], int):
             return jsonify({"code": 400, "message": f"Configuration applied, but no valid cameras found to start processing.错误请求: 字段 '{field}' 必须是整数。"}), 400
        if field == 'open_or_close' and detection_cfg[field] not in [0, 1]: # Check for 0 or 1
             return jsonify({"code": 400, "message": f"Configuration applied, but no valid cameras found to start processing.错误请求: 字段 '{field}' 必须是 0 或 1。"}), 400

    if shared_state.detect_face_model is None or shared_state.behavior_cfg is None or shared_state.predictor is None:
         logging.warning('API服务器：模型尚未加载，但收到配置请求。行为检测可能无法正常工作。')
         return jsonify({'code': 400, 'message': 'Configuration applied, but no valid cameras found to start processing.模型尚未加载，行为检测可能无法正常工作。请先加载模型。'}), 400
         

    # 如果摄像头为空
    if not data.get('camera'): 
        logging.info("API服务器：收到空摄像头配置或无摄像头。")
        return jsonify({'code': 400, 'message': 'Configuration applied, but no valid cameras found to start processing. camera字典为空,未能启动相关线程'})

    with status_lock: # 更新新的配置文件
        shared_state.current_config = copy.deepcopy(data)
        shared_state.status_info['configuration'] = shared_state.current_config # 更新当前配置文件状态
        
    result = start_processing(shared_state.current_config)

    # Return 200 OK, message indicates detailed outcome
    return jsonify({'code': 200, 'message': f'Configuration applied successfully. Processing started/restarted.{result["message"]}'}), 200


if __name__ == '__main__':
    #测试情况下使用
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s')
    
    # Mock shared_state for standalone testing
    shared_state.running = True
    shared_state.processing_active = False
    shared_state.q = queue.Queue(maxsize=1000)
    shared_state.status_info = { 'receivers': {}, 'processing_status': {}, 'configuration': None }
    shared_state.receive_threads = {}
    shared_state.display_thread = None
    shared_state.current_config = {}
    # Models (detect_face_model, behavior_cfg, predictor) would be None unless mocked

    logging.info(f"启动独立的 API 服务器进行测试 (端口{shared_state.current_config.get('flask', '').get('port')})...")
    app.run(host='0.0.0.0', port=shared_state.current_config.get('flask', '').get('port'), debug=False)