import os
import sys

import torch


gpu_available = torch.cuda.is_available()


def get_num_worker_threads():
    debugging = sys.monitoring.get_tool(sys.monitoring.DEBUGGER_ID) is not None
    return 0 if debugging else os.cpu_count() // 2

