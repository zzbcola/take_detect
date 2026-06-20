"""
此模块包含视频帧处理、人员检测和行为分析的核心逻辑。
"""
import time
import logging
import queue
import numpy as np
from threading import Thread
from concurrent.futures import ThreadPoolExecutor
import shared_state 
import yaml
from utils import save_video

from shared_state import (running, processing_active, status_info, status_lock, q, 
                          get_nowtime, current_config, detect_face_model, 
                          behavior_cfg, predictor)

from behavior_detect import predict_behavior, detect_person
from utils import send_detection_info # Import the centralized function

def Display():
    """对获取帧进行行为识别"""
    logging.info("显示/处理线程启动.")

    frames_per_second = 25 # 拉取视频帧数
    last_person_detection_time = {} 
    person_detection_interval_default = 10 # 人物识别检测间隔
    seconds_to_capture_default = 10 # 拉取视频的秒数
    camera_detect_status = {}
    
    while shared_state.processing_active and running: 
        current_detection_cfg_dict = None
        current_seconds_to_capture = seconds_to_capture_default

        with status_lock: 
            if shared_state.current_config and 'detection' in shared_state.current_config: # Check shared_state.current_config
                current_detection_cfg_dict = shared_state.current_config['detection']
                open_status = bool(current_detection_cfg_dict.get('open_or_close', False))
                for cam_id in list(shared_state.current_config.get('camera').keys()):
                    camera_detect_status[cam_id] = open_status

                # 当检测状态不开启时，避免新传入的间隔interval影响正常帧的判断，应该使其不变
                if current_detection_cfg_dict.get('open_or_close'):
                    current_person_detection_interval = current_detection_cfg_dict.get('interval', person_detection_interval_default)
                elif not current_detection_cfg_dict.get('open_or_close') and \
                    current_detection_cfg_dict['interval'] != current_person_detection_interval: 
                    for cam_id in list(shared_state.current_config.get('camera').keys()):
                        logging.info(f'当前摄像头{cam_id}未开启检测, 为避免影响其他摄像头检测间隔，检测间隔参数无法修改')
                current_seconds_to_capture = current_detection_cfg_dict.get('seconds_to_capture', seconds_to_capture_default)
        # 所有摄像头都关闭检测时，进入低活跃度模式
        if all(status == False for status in camera_detect_status.values()):
            logging.info('Display: 当前没有摄像头需要行为检测，进入低活跃度模式')
            time.sleep(5)
            continue

        frames_to_capture_count = frames_per_second * current_seconds_to_capture
        
        try:
            item = shared_state.q.get(timeout=1) # Use shared_state.q
        except queue.Empty:
            continue # No frame, re-check conditions and config

        frame = item['frame']
        camera_id = item['camera_id']
        current_time = time.time()

        # 执行摄像头是否开启检测
        camera_specific_detection_is_enabled = False
        rtsp_url_for_cam = "" 
        with status_lock:
            receiver_s_info = shared_state.status_info.get('receivers', {}).get(camera_id)
            # receiver_s_info['detect_enable'] = bool(shared_state.status_info.get('configuration')['detection']['open_or_close'])
            if receiver_s_info:
                camera_specific_detection_is_enabled = receiver_s_info.get('detect_enable', False)
                rtsp_url_for_cam = receiver_s_info.get('url', '') 
                camera_ip = receiver_s_info.get('camera_ip', '')
                cameraIndexCode = receiver_s_info.get('cameraIndexCode', '')
            
            # 初始化 processing_status
            cam_proc_status = shared_state.status_info.setdefault('processing_status', {}).setdefault(camera_id, {})
            if not cam_proc_status: # If empty dict was just set
                cam_proc_status.update({
                    'status': 'initializing', 'last_event': None,
                    'last_time_update': {'start_time': '', 'end_time': ''},
                    'detect_status': '',
                    'camera_ip': ''
                })
        # 特定摄像头检测没有开启时
        if not camera_specific_detection_is_enabled:
            with status_lock:
                if receiver_s_info:
                    current_cam_status = shared_state.status_info['processing_status'][camera_id].get('status')
                    new_cam_status = 'idle - detection disabled for this camera'
                    if current_cam_status != new_cam_status:
                        shared_state.status_info['processing_status'][camera_id]['status'] = new_cam_status
            # logging.info(f"Display: 跳过来自摄像头 '{camera_id}' 的帧，因为该摄像头的行为检测已禁用。")
            continue # 跳过没有开启检测的摄像头帧


        last_detection_time_for_cam = last_person_detection_time.get(camera_id, 0)

        if current_time - last_detection_time_for_cam >= current_person_detection_interval: 
            if shared_state.detect_face_model is None: # Check shared_state model
                logging.error(f"[{camera_id}] 人体检测模型未加载，无法进行检测。")
                time.sleep(current_person_detection_interval) 
                continue

            has_person = detect_person(frame, shared_state.detect_face_model) # Use shared_state model
            last_person_detection_time[camera_id] = current_time

            # 每隔一次人脸检测时间保存一次视频
            
            # save_frames_list = [frame]
            # frames_collected_count_test = 1
            # while frames_collected_count_test < frames_to_capture_count:
            #     next_item_in_q_test = shared_state.q.get(timeout=0.5) 
            #     if next_item_in_q_test['camera_id'] == camera_id:
            #         save_frames_list.append(next_item_in_q_test['frame'])
            #         frames_collected_count_test += 1
            # print(f'已经捕获到{frames_collected_count_test}帧，现在进行视频保存')
            # save_video(save_frames_list)
            
            
            if has_person:
                logging.info(f"[{camera_id}] 检测到人。将捕获 {current_seconds_to_capture} 秒 ({frames_to_capture_count} 帧)。")
                behavior_frames_list = [frame]
                frames_collected_count = 1
                capture_start_time = time.time()
                event_record_time = {'start_time': get_nowtime(), 'end_time': ""} # Use shared_state.get_nowtime

                while frames_collected_count < frames_to_capture_count and \
                      (time.time() - capture_start_time < current_seconds_to_capture + 10) and \
                      shared_state.processing_active and running: 
                    try:
                        next_item_in_q = shared_state.q.get(timeout=0.5) 
                        if next_item_in_q['camera_id'] == camera_id:
                            behavior_frames_list.append(next_item_in_q['frame'])
                            frames_collected_count += 1
                        else:
                             try:
                                 shared_state.q.put_nowait(next_item_in_q) # Put back other camera's frame
                             except queue.Full:
                                 logging.debug(f"捕获 [{camera_id}] 帧时队列已满，丢弃来自 [{next_item_in_q['camera_id']}] 的帧")
                    except queue.Empty:
                        time.sleep(0.05)
                        continue
                event_record_time['end_time'] = get_nowtime() # Use shared_state.get_nowtime

                if not (shared_state.processing_active and running): break 

                # 保存有人在的时候的视频
                # save_video(behavior_frames_list)

                logging.info(f'[{camera_id}] 帧收集完成 (收集到 {frames_collected_count} 帧). 开始行为检测.')
                final_frames_array = np.array(behavior_frames_list) if behavior_frames_list else np.array([])

                if final_frames_array.size > 0:
                    if shared_state.behavior_cfg is None or shared_state.predictor is None: # Check shared_state models
                        logging.error(f"[{camera_id}] 行为检测模型或配置未加载，无法进行预测。")
                        continue

                    try:
                        with ThreadPoolExecutor(max_workers=1) as behavior_executor:
                             future_result = behavior_executor.submit(predict_behavior, final_frames_array.copy(), 
                                                                shared_state.behavior_cfg, shared_state.predictor)
                             detected_behavior = future_result.result() 

                        if detected_behavior:
                            logging.info(f"[{camera_id}] 检测到拿取物品的行为: {detected_behavior}")
                            alarmType='DETECTED'
                            with status_lock: 
                                cam_status_info = shared_state.status_info['processing_status'][camera_id]
                                cam_status_info['detect_status'] = '检测到取物行为'
                                cam_status_info['last_event'] = f'pick_detected: {detected_behavior}'
                                cam_status_info['last_time_update'] = event_record_time
                                cam_status_info['status'] = 'event_detected'
                            # send_detection_info uses shared_state.api_endpoint internally
                            send_info_thread = Thread(target=send_detection_info, 
                                                      args=(camera_id, alarmType, camera_ip, rtsp_url_for_cam, event_record_time['start_time'], event_record_time['end_time'], cameraIndexCode))
                            send_info_thread.start()
                        else:
                            logging.info(f'[{camera_id}] 未检测到特定行为.')
                            with status_lock: 
                                cam_status_info = shared_state.status_info['processing_status'][camera_id]
                                cam_status_info['detect_status'] = '未发生取物行为'
                                cam_status_info['last_event'] = 'no_specific_behavior'
                                cam_status_info['last_time_update'] = event_record_time
                                cam_status_info['status'] = 'processing_no_event'
                    except Exception as e_behavior:
                         logging.error(f"[{camera_id}] 行为检测出错: {e_behavior}", exc_info=True)
                         with status_lock:
                            shared_state.status_info['processing_status'][camera_id]['status'] = 'error_in_behavior_detection'
                else:
                     logging.warning(f"[{camera_id}] 收集到的帧为空，无法进行行为检测.")
                     with status_lock:
                        shared_state.status_info['processing_status'][camera_id]['status'] = 'empty_frames_for_detection'
            else: 
                logging.info(f"[{camera_id}] 未检测到人.") # Can be too verbose

        else: 
            time.sleep(0.01) 

    logging.info("显示/处理线程停止.")
    with status_lock: # Final status update for global processing
        status_info.setdefault('processing_status', {})['global'] = 'stopped'