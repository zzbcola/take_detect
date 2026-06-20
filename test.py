from flask import Flask, request, jsonify
import logging
import time
from datetime import datetime

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)

# 存储接收到的检测信息
detection_records = []

@app.route('/api/cwms/person/detected', methods=['POST'])
def receive_detection():
    """接收来自get_video.py的检测信息"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"resp_code": 1, "resp_msg": "未接收到有效数据"}), 400
        
        # 检查必要字段
        required_fields = ['camera_ip', 'camera_url', 'start_time', 'end_time']
        for field in required_fields:
            if field not in data:
                return jsonify({"resp_code": 1, "resp_msg": f"缺少必要字段: {field}"}), 400
        
        # 记录接收到的信息
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        record = {
            "timestamp": timestamp,
            "data": data
        }
        detection_records.append(record)
        
        logger.info(f"接收到检测信息: {data}")
        
        # 返回成功响应
        return jsonify({"resp_code": 0, "resp_msg": "检测信息接收成功"}), 200
    
    except Exception as e:
        logger.error(f"处理检测信息时出错: {e}")
        return jsonify({"resp_code": 1, "resp_msg": f"服务器处理错误: {str(e)}"}), 500

@app.route('/api/detection_records', methods=['GET'])
def get_detection_records():
    """获取所有接收到的检测记录"""
    return jsonify({
        "count": len(detection_records),
        "records": detection_records
    })

if __name__ == '__main__':
    # 确保api_endpoint变量在get_video.py中指向此服务
    logger.info("启动测试服务器，等待接收检测信息...")
    logger.info("请确保在main.py中设置api_endpoint为: http://127.0.0.1:17024/api/cwms/person/detected")
    app.run(host='127.0.0.1', port=17024, debug=True)
