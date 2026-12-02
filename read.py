import matplotlib.pyplot as plt
import numpy as np

# 文件路径和起始行号
file_path = r'/root/pinxuanli/iclr2025/LoCoOp-master/parampter/output_oodloss/imagenet/LoCoOp/vit_b16_ep50_1shots/nctx16_cscFalse_ctpend/seed2/lambda0.5/log.txt'
start_line = 484  # 从第383行开始读取

# 初始化存储数据的列表
u_values = []
loss1_values = []  # 第一个负数值
loss2_values = []  # 第二个负数值
loss_global_values = []
loss_local_ood_values = []
batch_indices = []  # 记录batch索引
epoch_batch_indices = []  # 记录epoch行的batch索引

# 打开文件并读取指定行之后的内容
with open(file_path, 'r') as f:
    # 跳过前382行
    for _ in range(start_line - 1):
        next(f)
    
    # 初始化batch计数器
    batch_counter = 0
    
    # 读取剩余行
    for line in f:
        line = line.strip()
        if not line:
            continue
            
        if line.startswith('loss:'):
            batch_counter += 1
            parts = line.split()
            if len(parts) >= 3:
                try:
                    loss1 = float(parts[1])
                    loss2 = float(parts[2])
                    loss1_values.append(-loss1)
                    loss2_values.append(-loss2)
                    batch_indices.append(batch_counter)
                except ValueError:
                    print(f"无法解析loss行: {line}")
        
        elif line.startswith('u:'):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    u_value = float(parts[1])
                    u_values.append(u_value)
                except ValueError:
                    print(f"无法解析u行: {line}")
        
        elif line.startswith('epoch'):
            parts = line.split()
            # 提取batch编号
            for part in parts:
                if part.startswith('batch'):
                    try:
                        batch_num = int(part.split('[')[1].split('/')[0])
                        epoch_batch_indices.append(batch_num)
                    except (IndexError, ValueError):
                        pass
            
            # 提取loss_global和loss_local_ood值
            loss_global = None
            loss_local_ood = None
            
            for i, part in enumerate(parts):
                if part == 'loss_global':
                    try:
                        loss_global = float(parts[i+1].strip('()'))
                    except (IndexError, ValueError):
                        pass
                elif part == 'loss_local_ood':
                    try:
                        loss_local_ood = float(parts[i+1].strip('()'))
                    except (IndexError, ValueError):
                        pass
            
            if loss_global is not None:
                loss_global_values.append(loss_global)
            if loss_local_ood is not None:
                loss_local_ood_values.append(loss_local_ood)

# 创建图表
plt.figure(figsize=(15, 10))

# 1. u值曲线
plt.subplot(2, 2, 1)
u_values = u_values[::31]
loss1_values = loss1_values[::31]
loss2_values = loss2_values[::31]
if u_values:
    plt.plot(range(0,len(u_values)), u_values, 'b-', marker='o')
    plt.title('u Value per Batch')
    plt.xlabel('Batch Index')
    plt.ylabel('u Value')
    plt.grid(True)
else:
    plt.text(0.5, 0.5, 'No u values found', ha='center', va='center')

# 2. loss第一个负数值曲线
plt.subplot(2, 2, 2)
if loss1_values:
    plt.plot(range(0,len(loss1_values)), loss1_values, 'r-', marker='o')
    plt.title('First Loss Value per Batch')
    plt.xlabel('Batch Index')
    plt.ylabel('Loss Value')
    plt.grid(True)
else:
    plt.text(0.5, 0.5, 'No loss values found', ha='center', va='center')

# 3. loss第二个负数值曲线
plt.subplot(2, 2, 3)
if loss2_values:
    plt.plot(range(0,len(loss2_values)), loss2_values, 'g-', marker='o')
    plt.title('Second Loss Value per Batch')
    plt.xlabel('Batch Index')
    plt.ylabel('Loss Value')
    plt.grid(True)
else:
    plt.text(0.5, 0.5, 'No loss values found', ha='center', va='center')

# 4. loss_global和loss_local_ood曲线
plt.subplot(2, 2, 4)
if loss_global_values and loss_local_ood_values:
    # 使用epoch_batch_indices作为横坐标
    plt.plot(range(0,len(loss_global_values)), loss_global_values, 'm-', marker='s', label=r'$\mathcal{L}_{\text{ID}}$')
    plt.plot(range(0,len(loss_local_ood_values)), loss_local_ood_values, 'c-', marker='^', label=r'$\mathcal{L}_{\text{OOD}}$')

    plt.xlabel('Batch Index')
    plt.ylabel('Loss Value')
    plt.legend()
    plt.grid(True)
else:
    plt.text(0.5, 0.5, 'No loss_global or loss_local_ood values found', ha='center', va='center')

plt.tight_layout()
plt.savefig('training_metrics.png', dpi=300)
plt.show()

# 打印数据统计信息
print(f"Processed {batch_counter} batches")
print(f"Found {len(u_values)} u values")
print(f"Found {len(loss1_values)} loss1 values")
print(f"Found {len(loss2_values)} loss2 values")
print(f"Found {len(loss_global_values)} loss_global values")
print(f"Found {len(loss_local_ood_values)} loss_local_ood values")