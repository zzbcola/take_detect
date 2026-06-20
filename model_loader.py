\
import logging
import os
from ultralytics import YOLO
from PaddleVideo.tools.predict import create_paddle_predictor
from PaddleVideo.paddlevideo.utils import get_config

import shared_state

from behavior_detect import behavior_parse_args

def initialize_models():
    """
    加载人物识别和行为识别的模型
    """
    if not shared_state.current_config:
        logging.error("模型加载: 配置无法加载共享状态. 不能初始化模型.")
        return False

    try:
        yolo_config = shared_state.current_config.get('detection', {}).get('face_detection', {})
        yolo_model_path = yolo_config.get('model_file')
        if not yolo_model_path:
             logging.error("模型加载: 无法加载人脸识别模型，因为配置文件中提供的人脸识别路径错误.")
             return False
        logging.info(f"模型加载: 加载人脸识别模型: {yolo_model_path}")
        shared_state.detect_face_model = YOLO(yolo_model_path)
        logging.info("模型加载: 人脸识别模型加载成功.")

        logging.info("模型加载: 初始化行为识别模型")
        
        behavior_detection_config = shared_state.current_config.get('detection', {}).get('behavior_detection', {})
        if not behavior_detection_config:
            logging.error("模型加载: '行为识别模型没有在配置中.")
            return False
        
        paddle_config_file_path = behavior_detection_config.get('config_file')
        if not paddle_config_file_path:
            logging.error("模型加载: '配置文件中行为识别模型为空.")
            return False


        behavior_args = behavior_parse_args(shared_state.current_config)
        
        if not behavior_args.config or not os.path.exists(behavior_args.config):
             logging.error(f"模型加载: 行为识别配置文件 '{behavior_args.config}' (来自behavior_args)未找到或路径无效.")
             return False

        shared_state.behavior_cfg = get_config(behavior_args.config, overrides=behavior_args.override, show=False)
        
        if not shared_state.behavior_cfg:
            logging.error("模型加载: 使用get_config加载PaddleVideo配置对象失败.")
            return False

        _, shared_state.predictor = create_paddle_predictor(behavior_args, shared_state.behavior_cfg)
        
        if shared_state.predictor is None:
            logging.error("模型加载: 创建PaddleVideo预测器实例失败.")
            return False
            
        logging.info("模型加载: PaddleVideo引擎初始化成功.")
        return True

    except FileNotFoundError as fnf_error: # Should be caught by os.path.exists, but as a safeguard
        logging.error(f"模型加载: 初始化过程中未找到模型文件或配置文件: {fnf_error}", exc_info=True)
        shared_state.detect_face_model = None
        shared_state.behavior_cfg = None
        shared_state.predictor = None
        return False
    except KeyError as ke:
        logging.error(f"模型加载: 模型初始化过程中配置缺少关键项: {ke}", exc_info=True)
        shared_state.detect_face_model = None
        shared_state.behavior_cfg = None
        shared_state.predictor = None
        return False
    except Exception as e:
        logging.error(f"模型加载: 模型初始化过程中出现严重错误: {e}", exc_info=True)
        shared_state.detect_face_model = None
        shared_state.behavior_cfg = None
        shared_state.predictor = None
        return False

