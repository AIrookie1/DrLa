import matplotlib.pyplot as plt
import numpy as np
import matplotlib

# 设置全局样式以匹配参考图片
plt.style.use('default')
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['mathtext.fontset'] = 'stix'

# 文件路径和起始行号
file_path = r'model-output/output/imagenet/LoCoOp/vit_b16_ep50_1shots/nctx16_cscFalse_ctpend/seed2/lambda0.2/log.txt'
start_line = 483  # 从第484行开始读取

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
    # 跳过前483行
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

# 应用参考图片的样式
plt.style.use('default')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['font.family'] = 'serif'

# 设置全局字体大小
plt.rcParams['font.size'] = 28  # 默认字体大小
plt.rcParams['axes.labelsize'] = 28  # 坐标轴标签字体大小
plt.rcParams['axes.titlesize'] = 28  # 标题字体大小
plt.rcParams['xtick.labelsize'] = 28  # x轴刻度标签字体大小
plt.rcParams['ytick.labelsize'] = 28 # y轴刻度标签字体大小
plt.rcParams['legend.fontsize'] = 22  # 图例字体大小

# 设置坐标轴边框粗细
plt.rcParams['axes.linewidth'] = 3.0  # 坐标轴边框粗细

# 对数据进行下采样（每31个点取一个）
u_values_sampled = u_values[::31]
loss1_sampled = loss1_values[::31]
loss2_sampled = loss2_values[::31]
batch_indices_sampled = list(range(0, len(u_values_sampled)))

# 创建第一个图表：u值曲线和loss曲线
if u_values_sampled and loss1_sampled and loss2_sampled:
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    
    # 设置坐标轴边框粗细
    
    # 绘制u值曲线（蓝色）
    color = 'tab:blue'
    ax1.set_xlabel('Epoch')  # 设置坐标轴标签字体大小
    ax1.set_ylabel(r'$u$', color=color)  # 设置坐标轴标签字体大小
    line1 = ax1.plot(batch_indices_sampled, u_values_sampled, color=color, marker='o', markersize=4, label=r'$u$')[0]
    ax1.tick_params(axis='y', labelcolor=color, width=2.0)  # 设置坐标刻度粗细
    
    # 创建第二个y轴（右侧）
    ax2 = ax1.twinx()
    
    # 设置第二个坐标轴边框粗细
    for spine in ax2.spines.values():
        spine.set_linewidth(2.0)  # 设置边框粗细
    
    color = 'tab:red'
    ax2.set_ylabel(r'$KL divergence$', color=color)  # 设置坐标轴标签字体大小
    
    # 绘制loss1曲线（红色）
    line2 = ax2.plot(batch_indices_sampled, loss1_sampled, color=color, linestyle='-', marker='s', markersize=4, label=r'$KL(f_{\theta}(x),\mathcal{U})$')[0]
    
    # 绘制loss2曲线（绿色）
    color = 'tab:green'
    line3 = ax2.plot(batch_indices_sampled, loss2_sampled, color=color, linestyle='-', marker='^', markersize=4, label=r'$KL(f_{\theta}(x),f_{g}(x))$')[0]
    ax2.tick_params(axis='y', labelcolor=color, width=2.0)  # 设置坐标刻度粗细
    
    # 添加图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')  # 设置图例字体大小
    
    ax1.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('u_and_loss_curves.png', dpi=1000, bbox_inches='tight')
    plt.close(fig1)
    print("Saved u_and_loss_curves.png")
else:
    print("No data found for u and loss curves")
    
loss_global_values = loss_global_values[::6]
loss_local_ood_values = loss_local_ood_values[::6]
# 创建第二个图表：loss_global和loss_local_ood曲线
if loss_global_values and loss_local_ood_values:
    fig2, ax = plt.subplots(figsize=(8, 6))
    
    
    # 使用epoch_batch_indices作为横坐标
    x_values = list(range(0, len(loss_global_values)))
    
    # 创建左侧Y轴（蓝色）用于loss_global
    color = 'tab:blue'
    ax.set_xlabel('Epoch')  # 设置坐标轴标签字体大小
    ax.set_ylabel(r'$\mathcal{L}_{ID}$', color=color)  # 设置坐标轴标签字体大小
    line1 = ax.plot(x_values, loss_global_values, color=color, linestyle='-', marker='s', markersize=6, label=r'$\mathcal{L}_{ID}$')[0]
    ax.tick_params(axis='y', labelcolor=color, width=2.0)  # 设置坐标刻度粗细
    
    # 创建右侧Y轴（红色）用于loss_local_ood
    ax2 = ax.twinx()
    
    # 设置第二个坐标轴边框粗细
    for spine in ax2.spines.values():
        spine.set_linewidth(2.0)  # 设置边框粗细
    
    color = 'tab:red'
    ax2.set_ylabel(r'$\mathcal{L}_{OOD}$', color=color)  # 设置坐标轴标签字体大小
    line2 = ax2.plot(x_values, loss_local_ood_values, color=color, linestyle='-', marker='^', markersize=6, label=r'$\mathcal{L}_{OOD}$')[0]
    ax2.tick_params(axis='y', labelcolor=color, width=2.0)  # 设置坐标刻度粗细
    
    # 添加图例
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right')  # 设置图例字体大小

    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('loss_global_local_curves.png', dpi=1000, bbox_inches='tight')
    plt.close(fig2)
    print("Saved loss_global_local_curves.png")
else:
    print("No data found for loss_global and loss_local_ood curves")

# 打印数据统计信息
print(f"Processed {batch_counter} batches")
print(f"Found {len(u_values)} u values")
print(f"Found {len(loss1_values)} loss1 values")
print(f"Found {len(loss2_values)} loss2 values")
print(f"Found {len(loss_global_values)} loss_global values")
print(f"Found {len(loss_local_ood_values)} loss_local_ood values")