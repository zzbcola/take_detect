"""
此模块负责加载和管理应用程序的配置。
"""
import yaml
import logging
import os
import copy # Add missing import

from shared_state import current_config, status_info, status_lock, api_endpoint as global_api_endpoint

def load_config(config_path='config.yaml'):
    """加载YAML配置文件"""
    global current_config, global_api_endpoint
    try:
        # 如果是相对路径，则相对于当前工作目录
        if not os.path.isabs(config_path):
            config_path = os.path.join(os.getcwd(), config_path)

        if not os.path.exists(config_path):
            logging.error(f"配置文件 {config_path} 未找到.")
            # 可以选择抛出异常或返回一个默认配置
            with status_lock:
                current_config = {'error': 'Config file not found'}
                status_info['configuration'] = None
            return False

        with open(config_path, 'r', encoding='utf-8') as f:
            loaded_config = yaml.safe_load(f)
        
        with status_lock:
            current_config.clear() # 清除旧配置
            current_config.update(loaded_config) # 更新为新配置
            status_info['configuration'] = copy.deepcopy(current_config) # 存储一份快照到status_info
            
            # 从配置中提取 API endpoint 并更新全局变量
            # 这确保了即使在其他模块导入 shared_state 之前，api_endpoint 也能被正确设置
            if 'api_endpoint' in current_config:
                global_api_endpoint = current_config['api_endpoint']
            elif 'api_server' in current_config and 'target_url' in current_config['api_server']:
                # 兼容旧的配置结构或提供备选方案
                global_api_endpoint = current_config['api_server']['target_url']
            else:
                logging.warning("配置文件中未找到 'api_endpoint' 或 'api_server.target_url'")

        logging.info(f"配置文件 {config_path} 加载成功.")
        return True
    except Exception as e:
        logging.error(f"加载配置文件 {config_path} 失败: {e}", exc_info=True)
        with status_lock:
            current_config = {'error': f'Failed to load config: {e}'}
            status_info['configuration'] = None
        return False

