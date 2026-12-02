import os
import re
import csv
import numpy as np
from pathlib import Path
from collections import defaultdict

def parse_log_file(file_path):
    """
    解析日志文件，提取需要的数据
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 从文件路径中提取lambda和seed
    file_path_obj = Path(file_path)
    path_parts = file_path_obj.parts
    
    # 初始化lambda和seed
    lambda_value = None
    seed_value = None
    
    # 在路径中查找seed和lambda
    for i, part in enumerate(path_parts):
        if part.startswith('seed') and part[4:].isdigit():
            seed_value = part[4:]  # 去掉"seed"前缀
        elif 'lambda_' in part:
            # 从目录名中提取lambda值，例如从"vit_b16_ep25_16shots_lambda_0.3_nctx16_cscFalse_ctpend_2026-01-07-14-39-18"中提取0.3
            match = re.search(r'lambda_([\d.]+)', part)
            if match:
                lambda_value = match.group(1)
    
    # 如果从路径中没找到lambda，尝试从日志内容中提取
    if lambda_value is None:
        lambda_match = re.search(r'lambda_value:\s*([\d.]+)', content)
        if lambda_match:
            lambda_value = lambda_match.group(1)
    
    # 如果从路径中没找到seed，尝试从日志内容中提取
    if seed_value is None:
        seed_match = re.search(r'seed:\s*([-\d]+)', content)
        if seed_match:
            seed_value = seed_match.group(1)
    
    results = {
        'filename': file_path_obj.name,
        'lambda': lambda_value,
        'seed': seed_value,
        'id_acc': None,
        'datasets': {},
        'MCM_avg': {'FPR': None, 'AUROC': None},
        'GL-MCM_avg': {'FPR': None, 'AUROC': None}
    }
    
    # 1. 提取ID准确率
    id_acc_match = re.search(r'Classification of ID dataset:([\d.]+)%', content)
    if id_acc_match:
        results['id_acc'] = float(id_acc_match.group(1))
    
    # 2. 提取MCM和GL-MCM的平均值
    # 匹配MCM平均值
    mcm_avg_match = re.search(r'MCM avg\. FPR:([\d.]+), AUROC:([\d.]+)', content)
    if mcm_avg_match:
        results['MCM_avg']['FPR'] = float(mcm_avg_match.group(1)) * 100
        results['MCM_avg']['AUROC'] = float(mcm_avg_match.group(2)) * 100
    
    # 匹配GL-MCM平均值
    gl_mcm_avg_match = re.search(r'GL-MCM avg\. FPR:([\d.]+), AUROC:([\d.]+)', content)
    if gl_mcm_avg_match:
        results['GL-MCM_avg']['FPR'] = float(gl_mcm_avg_match.group(1)) * 100
        results['GL-MCM_avg']['AUROC'] = float(gl_mcm_avg_match.group(2)) * 100
    
    # 3. 数据集列表
    dataset_names = ['iNaturalist', 'SUN', 'places365', 'Texture']
    
    for dataset in dataset_names:
        # 找到数据集开始位置
        dataset_start = content.find(f'Evaluting OOD dataset {dataset}')
        if dataset_start == -1:
            continue
            
        dataset_section = content[dataset_start:]
        
        # 提取MCM结果
        mcm_match = re.search(r'MCM score[\s\S]*?FPR:([\d.]+), AUROC:([\d.]+)', dataset_section)
        if mcm_match:
            mcm_fpr = float(mcm_match.group(1)) * 100
            mcm_auroc = float(mcm_match.group(2)) * 100
        else:
            mcm_fpr = None
            mcm_auroc = None
        
        # 提取GL-MCM结果
        gl_mcm_match = re.search(r'GL-MCM score[\s\S]*?FPR:([\d.]+), AUROC:([\d.]+)', dataset_section)
        if gl_mcm_match:
            gl_fpr = float(gl_mcm_match.group(1)) * 100
            gl_auroc = float(gl_mcm_match.group(2)) * 100
        else:
            gl_fpr = None
            gl_auroc = None
        
        results['datasets'][dataset] = {
            'MCM': {'FPR': mcm_fpr, 'AUROC': mcm_auroc},
            'GL-MCM': {'FPR': gl_fpr, 'AUROC': gl_auroc}
        }
    
    return results

def process_log_files(output_folder='output'):
    """
    递归处理所有日志文件，只处理16shot的数据
    """
    all_results = []
    
    # 递归查找所有以log.txt开头的文件
    for root, dirs, files in os.walk(output_folder):
        for file in files:
            if file.startswith('log.txt-'):
                file_path = os.path.join(root, file)
                
                # 检查是否包含16shots，不包含1shots
                if '16shots' in file_path and '1shots' not in file_path:
                    print(f"处理文件: {file_path}")
                    try:
                        result = parse_log_file(file_path)
                        all_results.append(result)
                    except Exception as e:
                        print(f"  解析文件 {file} 时出错: {e}")
                else:
                    # 检查文件路径是否包含shots信息
                    if 'shots' in file_path:
                        if '1shots' in file_path:
                            print(f"跳过1shot文件: {file_path}")
                        else:
                            print(f"跳过非16shot文件: {file_path}")
                    else:
                        print(f"跳过无shot信息文件: {file_path}")
    
    return all_results

def calculate_lambda_statistics(results):
    """
    计算每个lambda的统计信息（平均值和标准差）
    """
    # 按lambda分组
    lambda_groups = defaultdict(list)
    for result in results:
        lambda_val = result.get('lambda', 'unknown')
        lambda_groups[lambda_val].append(result)
    
    # 计算每个lambda的统计信息
    lambda_stats = {}
    
    for lambda_val, lambda_results in lambda_groups.items():
        if lambda_val == 'unknown':
            continue
            
        # 初始化数据结构
        lambda_stats[lambda_val] = {
            'MCM': defaultdict(lambda: {'values': []}),
            'GL-MCM': defaultdict(lambda: {'values': []})
        }
        
        # 收集数据
        for result in lambda_results:
            # ID准确率
            if result['id_acc'] is not None:
                lambda_stats[lambda_val]['MCM']['ID_acc']['values'].append(result['id_acc'])
                lambda_stats[lambda_val]['GL-MCM']['ID_acc']['values'].append(result['id_acc'])
            
            # 各数据集指标
            datasets = ['iNaturalist', 'SUN', 'places365', 'Texture']
            for dataset in datasets:
                if dataset in result['datasets']:
                    # MCM数据
                    mcm_data = result['datasets'][dataset]['MCM']
                    if mcm_data['FPR'] is not None:
                        lambda_stats[lambda_val]['MCM'][f'{dataset}_FPR']['values'].append(mcm_data['FPR'])
                    if mcm_data['AUROC'] is not None:
                        lambda_stats[lambda_val]['MCM'][f'{dataset}_AUROC']['values'].append(mcm_data['AUROC'])
                    
                    # GL-MCM数据
                    gl_data = result['datasets'][dataset]['GL-MCM']
                    if gl_data['FPR'] is not None:
                        lambda_stats[lambda_val]['GL-MCM'][f'{dataset}_FPR']['values'].append(gl_data['FPR'])
                    if gl_data['AUROC'] is not None:
                        lambda_stats[lambda_val]['GL-MCM'][f'{dataset}_AUROC']['values'].append(gl_data['AUROC'])
            
            # 平均值
            if result['MCM_avg']['FPR'] is not None:
                lambda_stats[lambda_val]['MCM']['avg_FPR']['values'].append(result['MCM_avg']['FPR'])
            if result['MCM_avg']['AUROC'] is not None:
                lambda_stats[lambda_val]['MCM']['avg_AUROC']['values'].append(result['MCM_avg']['AUROC'])
            
            if result['GL-MCM_avg']['FPR'] is not None:
                lambda_stats[lambda_val]['GL-MCM']['avg_FPR']['values'].append(result['GL-MCM_avg']['FPR'])
            if result['GL-MCM_avg']['AUROC'] is not None:
                lambda_stats[lambda_val]['GL-MCM']['avg_AUROC']['values'].append(result['GL-MCM_avg']['AUROC'])
        
        # 计算平均值和标准差
        for method in ['MCM', 'GL-MCM']:
            for metric, data in lambda_stats[lambda_val][method].items():
                values = data['values']
                if values:
                    data['mean'] = np.mean(values)
                    data['std'] = np.std(values, ddof=1)  # 样本标准差
                else:
                    data['mean'] = None
                    data['std'] = None
    
    return lambda_stats

def format_mean_std(mean, std, decimal_places=2):
    """
    格式化平均值为"平均值±标准差"的格式
    """
    if mean is None or std is None:
        return 'N/A'
    
    if decimal_places == 0:
        return f"{mean:.0f}±{std:.0f}"
    elif decimal_places == 1:
        return f"{mean:.1f}±{std:.1f}"
    else:  # decimal_places == 2
        return f"{mean:.2f}±{std:.2f}"

def save_to_csv(results, output_file='log_results.csv'):
    """
    将结果保存到CSV文件
    """
    datasets = ['iNaturalist', 'SUN', 'places365', 'Texture']
    
    # 计算lambda统计信息
    lambda_stats = calculate_lambda_statistics(results)
    
    with open(output_file, 'w', newline='', encoding='utf-8-sig') as csvfile:
        writer = csv.writer(csvfile)
        
        # 写入表头
        header = ['文件名', 'lambda', 'seed', '方法', 'ID准确率(%)']
        
        # 为每个数据集添加FPR和AUROC列
        for dataset in datasets:
            header.append(f'{dataset}_FPR95(%)')
            header.append(f'{dataset}_AUROC(%)')
        
        # 添加平均FPR和平均AUROC列
        header.append('平均_FPR95(%)')
        header.append('平均_AUROC(%)')
        
        writer.writerow(header)
        
        # 按lambda和seed排序
        results.sort(key=lambda x: (x.get('lambda', ''), x.get('seed', '')))
        
        # 记录当前lambda
        current_lambda = None
        
        # 写入原始数据
        for result in results:
            filename = result['filename']
            lambda_val = result['lambda'] if result['lambda'] is not None else 'N/A'
            seed_val = result['seed'] if result['seed'] is not None else 'N/A'
            id_acc = result['id_acc']
            id_acc_str = f"{id_acc:.2f}" if id_acc is not None else 'N/A'
            
            # 如果lambda变化，添加分隔行
            if lambda_val != current_lambda and current_lambda is not None:
                # 添加分隔行
                writer.writerow([])
            
            current_lambda = lambda_val
            
            # 准备MCM行
            mcm_row = [filename, lambda_val, seed_val, 'MCM', id_acc_str]
            for dataset in datasets:
                if dataset in result['datasets']:
                    mcm_data = result['datasets'][dataset]['MCM']
                    mcm_fpr = f"{mcm_data['FPR']:.2f}" if mcm_data['FPR'] is not None else 'N/A'
                    mcm_auroc = f"{mcm_data['AUROC']:.2f}" if mcm_data['AUROC'] is not None else 'N/A'
                else:
                    mcm_fpr = 'N/A'
                    mcm_auroc = 'N/A'
                mcm_row.extend([mcm_fpr, mcm_auroc])
            
            # 添加MCM平均值
            mcm_avg_fpr = f"{result['MCM_avg']['FPR']:.2f}" if result['MCM_avg']['FPR'] is not None else 'N/A'
            mcm_avg_auroc = f"{result['MCM_avg']['AUROC']:.2f}" if result['MCM_avg']['AUROC'] is not None else 'N/A'
            mcm_row.extend([mcm_avg_fpr, mcm_avg_auroc])
            
            writer.writerow(mcm_row)
            
            # 准备GL-MCM行
            gl_row = [filename, lambda_val, seed_val, 'GL-MCM', id_acc_str]
            for dataset in datasets:
                if dataset in result['datasets']:
                    gl_data = result['datasets'][dataset]['GL-MCM']
                    gl_fpr = f"{gl_data['FPR']:.2f}" if gl_data['FPR'] is not None else 'N/A'
                    gl_auroc = f"{gl_data['AUROC']:.2f}" if gl_data['AUROC'] is not None else 'N/A'
                else:
                    gl_fpr = 'N/A'
                    gl_auroc = 'N/A'
                gl_row.extend([gl_fpr, gl_auroc])
            
            # 添加GL-MCM平均值
            gl_avg_fpr = f"{result['GL-MCM_avg']['FPR']:.2f}" if result['GL-MCM_avg']['FPR'] is not None else 'N/A'
            gl_avg_auroc = f"{result['GL-MCM_avg']['AUROC']:.2f}" if result['GL-MCM_avg']['AUROC'] is not None else 'N/A'
            gl_row.extend([gl_avg_fpr, gl_avg_auroc])
            
            writer.writerow(gl_row)
        
        # 在末尾添加lambda统计信息（平均值±标准差）
        if lambda_stats:
            # 添加空行分隔
            writer.writerow([])
            writer.writerow(['=' * 30 + ' Lambda统计信息（平均值±标准差） ' + '=' * 30])
            
            # 按lambda值排序
            sorted_lambdas = sorted(lambda_stats.keys())
            
            for lambda_val in sorted_lambdas:
                if lambda_val == 'unknown':
                    continue
                    
                # 写入lambda统计信息标题
                writer.writerow([])
                writer.writerow([f'lambda={lambda_val} 统计信息'])
                
                # 写入MCM统计信息行
                mcm_stats = lambda_stats[lambda_val]['MCM']
                mcm_stat_row = ['平均值±标准差', lambda_val, '平均值±标准差', 'MCM', 
                               format_mean_std(mcm_stats.get('ID_acc', {}).get('mean'), mcm_stats.get('ID_acc', {}).get('std'), 2)]
                
                for dataset in datasets:
                    fpr_key = f'{dataset}_FPR'
                    auroc_key = f'{dataset}_AUROC'
                    
                    fpr_mean = mcm_stats.get(fpr_key, {}).get('mean')
                    fpr_std = mcm_stats.get(fpr_key, {}).get('std')
                    auroc_mean = mcm_stats.get(auroc_key, {}).get('mean')
                    auroc_std = mcm_stats.get(auroc_key, {}).get('std')
                    
                    mcm_stat_row.extend([
                        format_mean_std(fpr_mean, fpr_std, 2),
                        format_mean_std(auroc_mean, auroc_std, 2)
                    ])
                
                # 添加平均FPR和AUROC
                avg_fpr_mean = mcm_stats.get('avg_FPR', {}).get('mean')
                avg_fpr_std = mcm_stats.get('avg_FPR', {}).get('std')
                avg_auroc_mean = mcm_stats.get('avg_AUROC', {}).get('mean')
                avg_auroc_std = mcm_stats.get('avg_AUROC', {}).get('std')
                
                mcm_stat_row.extend([
                    format_mean_std(avg_fpr_mean, avg_fpr_std, 2),
                    format_mean_std(avg_auroc_mean, avg_auroc_std, 2)
                ])
                
                writer.writerow(mcm_stat_row)
                
                # 写入GL-MCM统计信息行
                gl_mcm_stats = lambda_stats[lambda_val]['GL-MCM']
                gl_mcm_stat_row = ['平均值±标准差', lambda_val, '平均值±标准差', 'GL-MCM',
                                  format_mean_std(gl_mcm_stats.get('ID_acc', {}).get('mean'), gl_mcm_stats.get('ID_acc', {}).get('std'), 2)]
                
                for dataset in datasets:
                    fpr_key = f'{dataset}_FPR'
                    auroc_key = f'{dataset}_AUROC'
                    
                    fpr_mean = gl_mcm_stats.get(fpr_key, {}).get('mean')
                    fpr_std = gl_mcm_stats.get(fpr_key, {}).get('std')
                    auroc_mean = gl_mcm_stats.get(auroc_key, {}).get('mean')
                    auroc_std = gl_mcm_stats.get(auroc_key, {}).get('std')
                    
                    gl_mcm_stat_row.extend([
                        format_mean_std(fpr_mean, fpr_std, 2),
                        format_mean_std(auroc_mean, auroc_std, 2)
                    ])
                
                # 添加平均FPR和AUROC
                avg_fpr_mean = gl_mcm_stats.get('avg_FPR', {}).get('mean')
                avg_fpr_std = gl_mcm_stats.get('avg_FPR', {}).get('std')
                avg_auroc_mean = gl_mcm_stats.get('avg_AUROC', {}).get('mean')
                avg_auroc_std = gl_mcm_stats.get('avg_AUROC', {}).get('std')
                
                gl_mcm_stat_row.extend([
                    format_mean_std(avg_fpr_mean, avg_fpr_std, 2),
                    format_mean_std(avg_auroc_mean, avg_auroc_std, 2)
                ])
                
                writer.writerow(gl_mcm_stat_row)
        
        # 添加汇总信息
        writer.writerow([])
        writer.writerow(['=' * 30 + ' 汇总信息 ' + '=' * 30])
        writer.writerow([f'总文件数: {len(results)}'])
        writer.writerow([f'总lambda数: {len(lambda_stats)}'])
    
    print(f"结果已保存到: {output_file}")
    
    # 统计信息
    print(f"\n处理完成统计:")
    print(f"  处理的日志文件数量: {len(results)}")
    print(f"  总行数: {len(results) * 2} (每个文件2行)")
    print(f"  每行列数: {len(header)}")
    
    # 统计不同的lambda和seed组合
    lambda_seed_set = set()
    lambda_count = defaultdict(int)
    for result in results:
        lambda_val = result.get('lambda', 'N/A')
        seed_val = result.get('seed', 'N/A')
        lambda_seed_set.add((lambda_val, seed_val))
        if lambda_val != 'N/A':
            lambda_count[lambda_val] += 1
    
    print(f"  不同的(lambda, seed)组合数量: {len(lambda_seed_set)}")
    if lambda_seed_set:
        print(f"  组合详情:")
        for lambda_val, seed_val in sorted(lambda_seed_set):
            print(f"    lambda={lambda_val}, seed={seed_val}")
    
    # 打印lambda统计信息
    print(f"\nLambda统计信息（平均值±标准差）:")
    for lambda_val, stats in lambda_stats.items():
        if lambda_val == 'unknown':
            continue
        print(f"  lambda={lambda_val}:")
        
        # MCM统计
        mcm_stats = stats['MCM']
        mcm_id_acc_mean = mcm_stats.get('ID_acc', {}).get('mean', 'N/A')
        mcm_id_acc_std = mcm_stats.get('ID_acc', {}).get('std', 'N/A')
        mcm_avg_fpr_mean = mcm_stats.get('avg_FPR', {}).get('mean', 'N/A')
        mcm_avg_fpr_std = mcm_stats.get('avg_FPR', {}).get('std', 'N/A')
        mcm_avg_auroc_mean = mcm_stats.get('avg_AUROC', {}).get('mean', 'N/A')
        mcm_avg_auroc_std = mcm_stats.get('avg_AUROC', {}).get('std', 'N/A')
        
        print(f"    MCM:")
        if mcm_id_acc_mean != 'N/A':
            print(f"      ID准确率: {format_mean_std(mcm_id_acc_mean, mcm_id_acc_std, 2)}%")
        if mcm_avg_fpr_mean != 'N/A':
            print(f"      平均FPR: {format_mean_std(mcm_avg_fpr_mean, mcm_avg_fpr_std, 2)}%")
        if mcm_avg_auroc_mean != 'N/A':
            print(f"      平均AUROC: {format_mean_std(mcm_avg_auroc_mean, mcm_avg_auroc_std, 2)}%")
        
        # GL-MCM统计
        gl_mcm_stats = stats['GL-MCM']
        gl_id_acc_mean = gl_mcm_stats.get('ID_acc', {}).get('mean', 'N/A')
        gl_id_acc_std = gl_mcm_stats.get('ID_acc', {}).get('std', 'N/A')
        gl_avg_fpr_mean = gl_mcm_stats.get('avg_FPR', {}).get('mean', 'N/A')
        gl_avg_fpr_std = gl_mcm_stats.get('avg_FPR', {}).get('std', 'N/A')
        gl_avg_auroc_mean = gl_mcm_stats.get('avg_AUROC', {}).get('mean', 'N/A')
        gl_avg_auroc_std = gl_mcm_stats.get('avg_AUROC', {}).get('std', 'N/A')
        
        print(f"    GL-MCM:")
        if gl_id_acc_mean != 'N/A':
            print(f"      ID准确率: {format_mean_std(gl_id_acc_mean, gl_id_acc_std, 2)}%")
        if gl_avg_fpr_mean != 'N/A':
            print(f"      平均FPR: {format_mean_std(gl_avg_fpr_mean, gl_avg_fpr_std, 2)}%")
        if gl_avg_auroc_mean != 'N/A':
            print(f"      平均AUROC: {format_mean_std(gl_avg_auroc_mean, gl_avg_auroc_std, 2)}%")
        print()

def main():
    # 处理日志文件
    print("开始处理日志文件...")
    print("注意：只处理16shot数据，跳过1shot和其他shot数据")
    print("-" * 80)
    
    results = process_log_files('output')
    
    if not results:
        print("未找到任何符合条件的日志文件！")
        return
    
    # 保存到CSV
    save_to_csv(results, 'log_results.csv')
    
    # 打印前几个文件的结果作为示例
    print("\n示例数据 (前2个文件):")
    print("=" * 200)
    for i, result in enumerate(results[:2]):
        print(f"\n文件名: {result['filename']}")
        print(f"路径信息: lambda={result.get('lambda', 'N/A')}, seed={result.get('seed', 'N/A')}")
        print(f"ID准确率: {result['id_acc']:.2f}%" if result['id_acc'] else "ID准确率: N/A")
        
        # 打印MCM行数据
        print("MCM行数据:")
        mcm_data = []
        for dataset in ['iNaturalist', 'SUN', 'places365', 'Texture']:
            if dataset in result['datasets']:
                data = result['datasets'][dataset]['MCM']
                mcm_data.extend([f"FPR={data['FPR']:.2f}%", f"AUROC={data['AUROC']:.2f}%"])
        print("各数据集: " + ", ".join(mcm_data))
        print(f"平均值: FPR={result['MCM_avg']['FPR']:.2f}%, AUROC={result['MCM_avg']['AUROC']:.2f}%" if result['MCM_avg']['FPR'] else "平均值: N/A")
        
        # 打印GL-MCM行数据
        print("GL-MCM行数据:")
        gl_data = []
        for dataset in ['iNaturalist', 'SUN', 'places365', 'Texture']:
            if dataset in result['datasets']:
                data = result['datasets'][dataset]['GL-MCM']
                gl_data.extend([f"FPR={data['FPR']:.2f}%", f"AUROC={data['AUROC']:.2f}%"])
        print("各数据集: " + ", ".join(gl_data))
        print(f"平均值: FPR={result['GL-MCM_avg']['FPR']:.2f}%, AUROC={result['GL-MCM_avg']['AUROC']:.2f}%" if result['GL-MCM_avg']['FPR'] else "平均值: N/A")
        
        if i < len(results[:2]) - 1:
            print("-" * 100)
    print("=" * 200)

if __name__ == "__main__":
    main()