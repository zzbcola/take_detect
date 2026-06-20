import cv2
import argparse
import numpy as np
import paddle
import paddle.nn.functional as F
import logging


def behavior_parse_args(config):
    def str2bool(v):
        return v.lower() in ("true", "t", "1")

    # general params
    parser = argparse.ArgumentParser("PaddleVideo Inference model script")
    parser.add_argument(
        '-c',
        '--config',
        type=str,
        default=config['detection']['behavior_detection']['config_file'],
        help='config file path')
    parser.add_argument(
        '-o',
        '--override',
        action='append',
        default=[],
        help='config options to be overridden')
    parser.add_argument(
        "--time_test_file",
        type=str2bool,
        default=False,
        help="whether input time test file")
    parser.add_argument("--model_file", type=str, default=config['detection']['behavior_detection']['model_file'])
    parser.add_argument("--params_file", type=str, default=config['detection']['behavior_detection']['params_file'])
    parser.add_argument("-b", "--batch_size", type=int, default=1)
    parser.add_argument("--use_gpu", type=str2bool, default=False)
    parser.add_argument("--use_xpu", type=str2bool, default=False)
    parser.add_argument("--use_npu", type=str2bool, default=False)
    parser.add_argument("--precision", type=str, default="fp32")
    parser.add_argument("--ir_optim", type=str2bool, default=True)
    parser.add_argument("--use_tensorrt", type=str2bool, default=False)
    parser.add_argument("--gpu_mem", type=int, default=8000)
    parser.add_argument("--enable_benchmark", type=str2bool, default=False)
    parser.add_argument("--enable_mkldnn", type=str2bool, default=False)
    parser.add_argument("--cpu_threads", type=int, default=None)
    parser.add_argument("--disable_glog", type=str2bool, default=False)
    # parser.add_argument("--hubserving", type=str2bool, default=False)  #TODO

    return parser.parse_args()

def process_result(output_list, top_k=1): # output_list is batched_outputs, e.g., [array_from_model_output]
    actual_model_output = output_list[0]

    # Apply softmax. Resulting shape (batch_size, num_classes)
    softmax_scores_np = F.softmax(paddle.to_tensor(actual_model_output), axis=-1).numpy()

    processed_results = []
    # Iterate over each item in the batch (even if batch_size is 1)
    for i in range(softmax_scores_np.shape[0]):
        item_scores = softmax_scores_np[i]  # Scores for the i-th item, shape (num_classes,)

        # Get indices of the top_k scores
        top_k_class_indices = np.argpartition(item_scores, -top_k)[-top_k:]
        
        # Sort these top_k class indices by their scores in descending order
        sorted_top_k_class_indices = top_k_class_indices[np.argsort(-item_scores[top_k_class_indices])]
        
        # Get the corresponding scores
        top_k_final_scores = item_scores[sorted_top_k_class_indices]
        
        result = {
            "topk_class": sorted_top_k_class_indices,
            "topk_scores": top_k_final_scores
        }
        processed_results.append(result)
    return processed_results

def process_frames(behavior_frames, behavior_cfg):
    img_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape((3, 1, 1)) # CHW for direct application
    img_std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape((3, 1, 1))  # CHW
    frames_len = behavior_frames.shape[0]
    num_seg = behavior_cfg.MODEL.backbone.num_seg
    average_dur = int(frames_len / num_seg) # 计算需要切割的片段 31
    offsets = []
    if average_dur > 0:
        offsets = np.array([
            int(average_dur / 2.0 + average_dur * x) # 取每个段的中间帧
            for x in range(num_seg)
        ])
    else:
        raise ValueError("采样的视频帧数较小，无法进行分析")
    # 确保索引在有效范围内
    offsets = np.clip(offsets, 0, frames_len - 1)

    # 根据计算出的偏移量选择帧
    sampled_frames = behavior_frames[offsets] # Shape (num_seg, C, H, W)

    processed_frames_list = []
    
    # 将抽样图片转换为模型输入格式
    for i in range(sampled_frames.shape[0]):
        frame = sampled_frames[i]
        img_hwc = frame
        # img_hwc = frame.transpose(2, 0, 1) # HWC
        h, w, _ = img_hwc.shape
        
        #对图形进行缩放
        short_size = behavior_cfg.PIPELINE.test.transform[0]['Scale']['short_size']
        if w < h:
            ow = short_size
            oh = int(h * float(short_size) / w)
        else:
            oh = short_size
            ow = int(w * float(short_size) / h)
        img_scaled = cv2.resize(img_hwc, (ow, oh), interpolation=cv2.INTER_LINEAR)

        # 对图像进行中心裁剪
        h_scaled, w_scaled, _ = img_scaled.shape
        target_size = behavior_cfg.PIPELINE.test.transform[1]['CenterCrop']['target_size']
        th, tw = target_size, target_size
        if w_scaled < tw or h_scaled < th:
             raise ValueError(f"缩放后的尺寸 ({w_scaled}x{h_scaled}) 小于裁剪尺寸 ({tw}x{th})")
        x1 = (w_scaled - tw) // 2
        y1 = (h_scaled - th) // 2
        img_cropped = img_scaled[y1:y1 + th, x1:x1 + tw, :] # (target_size, target_size, C)
        processed_frames_list.append(img_cropped)
    
    img_array_thwc = np.stack(processed_frames_list, axis=0) # Shape (num_seg, target_size, target_size, C)
    img_array = np.transpose(img_array_thwc, (0, 3, 1, 2))
    img_array = np.expand_dims(np.expand_dims(img_array, axis=0), axis=0) # Shape (1, num_seg, C, target_size, target_size)

    # 归一化操作
    behavior_batch = (img_array.astype(np.float32) / 255.0 - img_mean) / img_std

    return behavior_batch

def predict_behavior(behavior_frames, behavior_cfg, predictor):

    # 获取输入输出张量
    input_names = predictor.get_input_names()
    output_names = predictor.get_output_names()
    input_tensor_list = []
    output_tensor_list = []
    for item in input_names:
        input_tensor_list.append(predictor.get_input_handle(item))
    for item in output_names:
        output_tensor_list.append(predictor.get_output_handle(item))

    # 对每一帧进行预处理
    batch_inputs = process_frames(behavior_frames, behavior_cfg)
    # 预测
    for j in range(len(input_tensor_list)):
        input_tensor_list[j].copy_from_cpu(batch_inputs[j])
    predictor.run()
    batched_outputs = []
    for k in range(len(output_tensor_list)):
        batched_outputs.append(output_tensor_list[k].copy_to_cpu())
    result_list = process_result(batched_outputs, top_k=1)
    if result_list[0]['topk_scores'].item() >= 0.95:
        return result_list[0]
    # else:
    #     return result_list


def detect_person(image_array, detect_face_model):
    """Detects persons in a given frame using the YOLO model."""
    if detect_face_model is None:
        logging.error("人脸/人体检测模型未初始化!")
        return False
    try:
        # Ensure image is in the correct format if necessary (e.g., BGR for OpenCV)
        # Assuming image_array is already a valid frame from cv2.read()
        results = detect_face_model.predict(
            source=image_array,
            conf=0.7, # Confidence threshold
            iou=0.6, # IoU threshold for NMS
            classes=[0], # Class index for 'person' in COCO dataset
            device='cpu', # Or 'cuda:0' if GPU is available and configured
            verbose=False # Reduce log spam from YOLO
        )
        # results is a list (usually of length 1 for a single image)
        # result.boxes contains detection boxes for that image
        has_person = len(results[0].boxes) > 0 if results else False
        return has_person
    except Exception as e:
        logging.error(f'人物检测出现错误: {e}', exc_info=True)
        return False