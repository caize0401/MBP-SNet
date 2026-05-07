import csv
import os
from pathlib import Path

def count_csv_rows_in_folder(folder_path):
    """
    统计文件夹下所有CSV文件的总行数（不包括表头）
    
    参数:
        folder_path: 文件夹路径
    """
    folder = Path(folder_path)
    
    if not folder.exists():
        print(f"错误：文件夹不存在: {folder_path}")
        return
    
    if not folder.is_dir():
        print(f"错误：路径不是文件夹: {folder_path}")
        return
    
    print(f"\n{'='*60}")
    print(f"统计文件夹: {folder_path}")
    print(f"{'='*60}\n")
    
    # 查找所有CSV文件
    csv_files = list(folder.glob("*.csv"))
    
    if not csv_files:
        print("未找到CSV文件")
        return
    
    print(f"找到 {len(csv_files)} 个CSV文件\n")
    print(f"开始统计...")
    print(f"{'-'*60}\n")
    
    total_rows = 0
    file_stats = []
    
    for file_idx, csv_file in enumerate(csv_files, 1):
        try:
            row_count = 0
            with open(csv_file, 'r', encoding='utf-8', newline='') as f:
                reader = csv.reader(f)
                
                # 跳过表头
                try:
                    header = next(reader)
                except StopIteration:
                    # 空文件
                    header = []
                
                # 统计数据行
                for row in reader:
                    row_count += 1
                
                total_rows += row_count
                file_stats.append({
                    'file': csv_file.name,
                    'rows': row_count,
                    'columns': len(header) if header else 0
                })
            
            # 每处理100个文件输出一次进度
            if file_idx % 100 == 0:
                print(f"已处理 {file_idx}/{len(csv_files)} 个文件，当前总行数: {total_rows:,}...")
        
        except Exception as e:
            print(f"警告：处理文件 {csv_file.name} 时出错: {e}")
            file_stats.append({
                'file': csv_file.name,
                'rows': 0,
                'columns': 0,
                'error': str(e)
            })
    
    # 输出统计结果
    print(f"{'-'*60}\n")
    print(f"{'='*60}")
    print("统计结果:")
    print(f"{'='*60}")
    print(f"CSV文件总数: {len(csv_files):,}")
    print(f"总行数（不包括表头）: {total_rows:,}")
    
    if file_stats:
        # 统计每个文件的行数分布
        row_counts = [stat['rows'] for stat in file_stats if 'error' not in stat]
        if row_counts:
            print(f"\n行数统计:")
            print(f"  最小行数: {min(row_counts):,}")
            print(f"  最大行数: {max(row_counts):,}")
            print(f"  平均行数: {sum(row_counts) / len(row_counts):,.2f}")
            
            # 统计列数（从第一个文件获取，假设所有文件列数相同）
            if file_stats[0]['columns'] > 0:
                print(f"\n列数: {file_stats[0]['columns']} (从第一个文件获取)")
        
        # 显示前10个文件的行数（按行数排序）
        sorted_stats = sorted([s for s in file_stats if 'error' not in s], 
                            key=lambda x: x['rows'], reverse=True)
        print(f"\n行数最多的前10个文件:")
        for i, stat in enumerate(sorted_stats[:10], 1):
            print(f"  {i:2d}. {stat['file']:40s} - {stat['rows']:>10,} 行")
        
        # 检查是否有错误文件
        error_files = [s for s in file_stats if 'error' in s]
        if error_files:
            print(f"\n警告：有 {len(error_files)} 个文件处理出错")
    
    print(f"\n{'='*60}\n")


def main():
    folder_path = r"F:\Datasets\AIS_data\data_origin\tb20190101"
    
    print("="*60)
    print("CSV文件行数统计工具")
    print("统计文件夹下所有CSV文件的总行数（不包括表头）")
    print("="*60)
    
    count_csv_rows_in_folder(folder_path)


if __name__ == "__main__":
    main()













