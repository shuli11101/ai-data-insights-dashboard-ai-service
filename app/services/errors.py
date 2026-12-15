"""业务层向接口层报告的模型调用错误。"""


class ModelUnavailable(Exception):
    """模型调用失败，调用方可以稍后重试。"""


class InvalidModelOutput(Exception):
    """模型返回的内容不符合业务约定。"""
