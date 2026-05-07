import csv
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
import numpy as np

def read_ship_types(folder_path):
    """
    读取文件夹中的船舶类型.csv文件
    
    参数:
        folder_path: 文件夹路径
    
    返回:
        ship_data: 列表，每个元素是{'SHIP_MMSI': mmsi, 'SHIP_TYPE_CODE': code}
    """
    csv_file = Path(folder_path) / "船舶类型.csv"
    
    if not csv_file.exists():
        print(f"警告：未找到文件: {csv_file}")
        return []
    
    ship_data = []
    try:
        with open(csv_file, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                mmsi = str(row.get('SHIP_MMSI', '')).strip()
                code = str(row.get('SHIP_TYPE_CODE', '')).strip()
                if mmsi and code:
                    # 统一处理：将9000和9001改成901
                    if code == '9000' or code == '9001':
                        code = '901'
                    # 过滤掉0开头的四位数字（读取错误）
                    if len(code) == 4 and code.startswith('0'):
                        continue
                    ship_data.append({'SHIP_MMSI': mmsi, 'SHIP_TYPE_CODE': code})
    except Exception as e:
        print(f"读取文件 {csv_file} 时出错: {e}")
        return []
    
    return ship_data


def get_category(code):
    """
    获取船舶类型的大类（首位数字）
    
    参数:
        code: 船舶类型编码（3位数字字符串）
    
    返回:
        大类代码（首位数字）
    """
    if code and len(code) >= 1:
        return code[0]
    return '0'


def analyze_folder(folder_path, folder_name):
    """
    分析单个文件夹的船舶类型分布
    
    参数:
        folder_path: 文件夹路径
        folder_name: 文件夹名称
    
    返回:
        type_counts: 字典，键为类型编码，值为数量
        category_counts: 字典，键为大类，值为数量
        total_ships: 总船舶数
    """
    ship_data = read_ship_types(folder_path)
    total_ships = len(ship_data)
    
    # 统计类型分布
    type_counts = Counter([item['SHIP_TYPE_CODE'] for item in ship_data])
    
    # 统计大类分布
    category_counts = Counter([get_category(item['SHIP_TYPE_CODE']) for item in ship_data])
    
    return dict(type_counts), dict(category_counts), total_ships


def analyze_all_folders(base_path):
    """
    分析所有文件夹并生成统计报告
    
    参数:
        base_path: 基础路径
    """
    base = Path(base_path)
    
    if not base.exists():
        print(f"错误：路径不存在: {base_path}")
        return
    
    # 获取所有子文件夹
    subfolders = [f for f in base.iterdir() if f.is_dir()]
    
    if len(subfolders) != 3:
        print(f"警告：找到 {len(subfolders)} 个子文件夹，期望3个")
    
    print(f"找到 {len(subfolders)} 个子文件夹\n")
    
    # 存储各文件夹的统计结果
    folder_stats = {}
    all_ships = {}  # 用于整体统计，键为MMSI，值为类型编码（去重）
    
    # 分析每个文件夹
    for folder in subfolders:
        folder_name = folder.name
        print(f"正在分析: {folder_name}...")
        
        type_counts, category_counts, total = analyze_folder(folder, folder_name)
        
        folder_stats[folder_name] = {
            'type_counts': type_counts,
            'category_counts': category_counts,
            'total_ships': total
        }
        
        # 收集所有船舶数据（用于整体统计）
        ship_data = read_ship_types(folder)
        for item in ship_data:
            mmsi = item['SHIP_MMSI']
            code = item['SHIP_TYPE_CODE']
            # 如果MMSI已存在，保留第一个（去重）
            if mmsi not in all_ships:
                all_ships[mmsi] = code
        
        print(f"  完成：{total} 艘船舶\n")
    
    # 整体统计（去重后）
    print("正在生成整体统计（根据SHIP_MMSI去重）...")
    overall_type_counts = Counter([code for code in all_ships.values()])
    overall_category_counts = Counter([get_category(code) for code in all_ships.values()])
    overall_total = len(all_ships)
    
    # 创建输出目录
    output_dir = Path(r"E:\AIS\task1\analysis\match_mmsi")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 生成统计报告和可视化
    generate_reports(folder_stats, overall_type_counts, overall_category_counts, overall_total, output_dir)
    generate_visualizations(folder_stats, overall_type_counts, overall_category_counts, overall_total, output_dir)
    
    print(f"\n所有结果已保存到: {output_dir}")


def generate_reports(folder_stats, overall_type_counts, overall_category_counts, overall_total, output_dir):
    """
    生成文本统计报告
    """
    report_file = output_dir / "ship_type_analysis_report.txt"
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("船舶类型统计分析报告\n")
        f.write("="*60 + "\n\n")
        
        # 各文件夹统计
        for folder_name, stats in folder_stats.items():
            f.write(f"【{folder_name}】\n")
            f.write("-"*60 + "\n")
            f.write(f"总船舶数: {stats['total_ships']:,}\n\n")
            
            # 类型分布
            f.write("类型分布（SHIP_TYPE_CODE）:\n")
            sorted_types = sorted(stats['type_counts'].items(), key=lambda x: int(x[0]) if x[0].isdigit() else 999)
            for code, count in sorted_types:
                f.write(f"  {code}: {count:,} 艘\n")
            
            f.write("\n大类分布（首位数字）:\n")
            sorted_cats = sorted(stats['category_counts'].items())
            for cat, count in sorted_cats:
                f.write(f"  {cat}xx: {count:,} 艘\n")
            
            f.write("\n" + "="*60 + "\n\n")
        
        # 整体统计
        f.write("【整体统计（根据SHIP_MMSI去重）】\n")
        f.write("-"*60 + "\n")
        f.write(f"总船舶数（去重后）: {overall_total:,}\n\n")
        
        f.write("类型分布（SHIP_TYPE_CODE）:\n")
        sorted_types = sorted(overall_type_counts.items(), key=lambda x: int(x[0]) if x[0].isdigit() else 999)
        for code, count in sorted_types:
            f.write(f"  {code}: {count:,} 艘\n")
        
        f.write("\n大类分布（首位数字）:\n")
        sorted_cats = sorted(overall_category_counts.items())
        for cat, count in sorted_cats:
            f.write(f"  {cat}xx: {count:,} 艘\n")
    
    print(f"  统计报告已保存: {report_file}")


def generate_visualizations(folder_stats, overall_type_counts, overall_category_counts, overall_total, output_dir):
    """
    生成可视化图表
    """
    # 1. 各文件夹类型分布对比
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    
    # 1.1 各文件夹类型分布（前20个）
    ax = axes[0, 0]
    for folder_name, stats in folder_stats.items():
        sorted_types = sorted(stats['type_counts'].items(), key=lambda x: int(x[0]) if x[0].isdigit() else 999)
        types = [x[0] for x in sorted_types[:20]]
        counts = [x[1] for x in sorted_types[:20]]
        ax.plot(types, counts, marker='o', label=folder_name, linewidth=2, markersize=6)
    ax.set_xlabel('Ship Type Code', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Type Distribution by Folder (Top 20)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # 1.2 各文件夹大类分布
    ax = axes[0, 1]
    categories = sorted(set([cat for stats in folder_stats.values() for cat in stats['category_counts'].keys()]))
    x = np.arange(len(categories))
    width = 0.25
    for idx, (folder_name, stats) in enumerate(folder_stats.items()):
        counts = [stats['category_counts'].get(cat, 0) for cat in categories]
        ax.bar(x + idx*width, counts, width, label=folder_name)
    ax.set_xlabel('Category (First Digit)', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Category Distribution by Folder', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels([f'{cat}xx' for cat in categories])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # 1.3 整体类型分布（前20个）
    ax = axes[1, 0]
    sorted_types = sorted(overall_type_counts.items(), key=lambda x: int(x[0]) if x[0].isdigit() else 999)
    types = [x[0] for x in sorted_types[:20]]
    counts = [x[1] for x in sorted_types[:20]]
    ax.bar(types, counts, color='steelblue', alpha=0.7)
    ax.set_xlabel('Ship Type Code', fontsize=12)
    ax.set_ylabel('Count (Deduplicated)', fontsize=12)
    ax.set_title('Overall Type Distribution (Top 20, Deduplicated)', fontsize=14, fontweight='bold')
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 1.4 整体大类分布
    ax = axes[1, 1]
    sorted_cats = sorted(overall_category_counts.items())
    categories = [f'{cat}xx' for cat, _ in sorted_cats]
    counts = [count for _, count in sorted_cats]
    colors = plt.cm.Set3(np.linspace(0, 1, len(categories)))
    ax.pie(counts, labels=categories, autopct='%1.1f%%', startangle=90, colors=colors)
    ax.set_title('Overall Category Distribution (Deduplicated)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / "ship_type_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  可视化图表已保存: {output_dir / 'ship_type_analysis.png'}")


def main():
    base_path = r"F:\Datasets\AIS_data\data_MMSI_match"
    
    print("="*60)
    print("船舶类型统计分析工具")
    print("="*60)
    print(f"\n分析路径: {base_path}\n")
    
    analyze_all_folders(base_path)
    
    print("\n" + "="*60)
    print("分析完成！")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()

