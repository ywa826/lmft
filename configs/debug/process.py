import subprocess
import time
import os
CHECK_INTERVAL = 30  # 秒
GPU_ID = 1 # 指定要監控的 GPU 編號
cmd = ["python", "src/train.py", "experiment=h_u_pm.yaml"]
THRESHOLD_MEM_MB = 25000  
while True:
    # 查詢所有 GPU 使用率
    result = subprocess.run(
        ["nvidia-smi", f"--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE,
        text=True
    )
    usage_list = [line.split(",") for line in result.stdout.strip().split("\n")]
    used = int(usage_list[GPU_ID][0])
    total = int(usage_list[GPU_ID][1])
    free = total - used

    
    if free > THRESHOLD_MEM_MB:
        print(f"GPU {GPU_ID} is free ({free} MB free). Starting program...")
        env = dict(**os.environ, CUDA_VISIBLE_DEVICES=str(GPU_ID))
        subprocess.run(cmd, env=env)
        break
    else:
        print(f"GPU {GPU_ID} busy ({free} MB free). Waiting {CHECK_INTERVAL}s...")
        time.sleep(CHECK_INTERVAL)
