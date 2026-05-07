import csv
import os
import sys
import time
from pathlib import Path

def is_empty(value):
    """检查值是否为空"""
    if value is None:
        return True
    value_str = str(value).strip()
    return value_str == '' or value_str.lower() == 'none' or value_str.lower() == 'null'


def clean_and_sort_csv(csv_file):
    """
    对单个CSV文件进行数据清洗和排序
    1. 删除userId或currTime为空的行
    2. 按currTime排序
    3. 填充空值：longitude、latitude、sog、cog、trueHeading
    """
    try:
        # 读取文件
        rows = []
        header = None
        
        # 需要检查的列
        required_columns = {
            'userId': None,
            'longitude': None,
            'latitude': None,
            'sog': None,
            'cog': None,
            'trueHeading': None,
            'currTime': None
        }
        
        print(f"  正在读取文件: {csv_file.name}...")
        
        with open(csv_file, 'r', encoding='utf-8', newline='') as f:
            reader = csv.reader(f)
            
            # 读取表头
            header = next(reader)
            
            # 找到所有需要的列的索引
            missing_columns = []
            for col_name in required_columns.keys():
                try:
                    required_columns[col_name] = header.index(col_name)
                except ValueError:
                    missing_columns.append(col_name)
            
            if missing_columns:
                print(f"    警告：未找到以下列: {', '.join(missing_columns)}，跳过此文件")
                return False
            
            # 读取所有数据行
            for row in reader:
                rows.append(row)
        
        original_count = len(rows)
        print(f"    读取完成，共 {original_count:,} 行数据")
        
        if original_count == 0:
            print(f"    文件为空，无需处理")
            return True
        
        # 第一步：删除userId或currTime为空的行
        print(f"    第一步：删除userId或currTime为空的行...")
        rows_filtered = []
        deleted_count = 0
        
        for row in rows:
            # 检查列数是否足够
            if len(row) <= max(required_columns['userId'], required_columns['currTime']):
                deleted_count += 1
                continue
            
            user_id = row[required_columns['userId']].strip() if len(row) > required_columns['userId'] else ''
            curr_time = row[required_columns['currTime']].strip() if len(row) > required_columns['currTime'] else ''
            
            # 如果userId或currTime为空，删除该行
            if not user_id or not curr_time:
                deleted_count += 1
                continue
            
            rows_filtered.append(row)
        
        print(f"      删除了 {deleted_count:,} 行，剩余 {len(rows_filtered):,} 行")
        
        if len(rows_filtered) == 0:
            print(f"    所有行都被删除，文件将为空")
            # 创建空文件（只有表头）
            temp_file = csv_file.with_suffix('.tmp')
            with open(temp_file, 'w', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(header)
            csv_file.unlink()
            temp_file.rename(csv_file)
            return True
        
        # 第二步：按currTime排序
        print(f"    第二步：按currTime排序...")
        start_sort = time.time()
        
        def sort_key(row):
            if len(row) > required_columns['currTime']:
                try:
                    curr_time_str = row[required_columns['currTime']].strip()
                    if curr_time_str:
                        return int(curr_time_str)
                except (ValueError, IndexError):
                    pass
            return float('inf')  # 无效值放在最后
        
        rows_sorted = sorted(rows_filtered, key=sort_key)
        sort_time = time.time() - start_sort
        print(f"      排序完成，耗时 {sort_time:.2f} 秒")
        
        # 第三步：填充空值
        print(f"    第三步：填充空值...")
        start_fill = time.time()
        
        # 需要填充的列（按填充规则分类）
        fill_with_prev_next = ['longitude', 'latitude', 'sog', 'cog', 'trueHeading']
        fill_with_zero = ['sog', 'cog', 'trueHeading']
        delete_if_empty = ['longitude', 'latitude']
        
        # 先确保所有行都有足够的列
        for row in rows_sorted:
            while len(row) <= max(required_columns.values()):
                row.append('')
        
        rows_cleaned = []
        filled_count = 0
        deleted_fill_count = 0
        
        # 第一遍：从上往下，用上一行填充
        for i, row in enumerate(rows_sorted):
            for col_name in fill_with_prev_next:
                col_idx = required_columns[col_name]
                value = row[col_idx].strip() if len(row) > col_idx else ''
                
                if is_empty(value) and i > 0:
                    prev_row = rows_sorted[i - 1]
                    if len(prev_row) > col_idx:
                        prev_value = prev_row[col_idx].strip()
                        if not is_empty(prev_value):
                            row[col_idx] = prev_value
                            filled_count += 1
        
        # 第二遍：从下往上，用下一行填充（只填充第一遍没填充的）
        for i in range(len(rows_sorted) - 1, -1, -1):
            row = rows_sorted[i]
            for col_name in fill_with_prev_next:
                col_idx = required_columns[col_name]
                value = row[col_idx].strip() if len(row) > col_idx else ''
                
                if is_empty(value) and i < len(rows_sorted) - 1:
                    next_row = rows_sorted[i + 1]
                    if len(next_row) > col_idx:
                        next_value = next_row[col_idx].strip()
                        if not is_empty(next_value):
                            row[col_idx] = next_value
                            filled_count += 1
        
        # 第三遍：处理仍然为空的列，并检查是否需要删除行
        for i, row in enumerate(rows_sorted):
            should_delete = False
            
            for col_name in fill_with_prev_next:
                col_idx = required_columns[col_name]
                value = row[col_idx].strip() if len(row) > col_idx else ''
                
                if is_empty(value):
                    # 对于sog、cog、trueHeading，赋值为0
                    if col_name in fill_with_zero:
                        row[col_idx] = '0'
                        filled_count += 1
                    # 对于longitude、latitude，标记为删除
                    elif col_name in delete_if_empty:
                        should_delete = True
                        break
            
            # 如果longitude或latitude仍然为空，删除该行
            if should_delete:
                deleted_fill_count += 1
                continue
            
            rows_cleaned.append(row)
        
        fill_time = time.time() - start_fill
        print(f"      填充完成：填充了 {filled_count:,} 个空值，删除了 {deleted_fill_count:,} 行，剩余 {len(rows_cleaned):,} 行")
        print(f"      耗时 {fill_time:.2f} 秒")
        
        if len(rows_cleaned) == 0:
            print(f"    所有行都被删除，文件将为空")
            # 创建空文件（只有表头）
            temp_file = csv_file.with_suffix('.tmp')
            with open(temp_file, 'w', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(header)
            csv_file.unlink()
            temp_file.rename(csv_file)
            return True
        
        # 第四步：写回文件
        print(f"    第四步：写入清洗后的数据...")
        start_write = time.time()
        
        # 创建临时文件
        temp_file = csv_file.with_suffix('.tmp')
        
        with open(temp_file, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)  # 写入表头
            writer.writerows(rows_cleaned)  # 写入清洗后的数据
        
        write_time = time.time() - start_write
        print(f"      写入完成，耗时 {write_time:.2f} 秒")
        
        # 替换原文件
        csv_file.unlink()  # 删除原文件
        temp_file.rename(csv_file)  # 重命名临时文件
        
        total_time = sort_time + fill_time + write_time
        print(f"  ✓ 完成！")
        print(f"    原始行数: {original_count:,}")
        print(f"    最终行数: {len(rows_cleaned):,}")
        print(f"    删除行数: {deleted_count + deleted_fill_count:,}")
        print(f"    总耗时: {total_time:.2f} 秒")
        
        return True
    
    except Exception as e:
        print(f"  ✗ 处理文件时出错: {e}")
        import traceback
        traceback.print_exc()
        return False


def process_folder(folder_path):
    """
    处理文件夹下所有CSV文件，进行数据清洗和排序
    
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
    print(f"处理文件夹: {folder_path}")
    print(f"{'='*60}\n")
    
    # 查找所有CSV文件
    csv_files = list(folder.glob("*.csv"))
    
    if not csv_files:
        print("未找到CSV文件")
        return
    
    print(f"找到 {len(csv_files):,} 个CSV文件")
    print(f"开始处理...\n")
    print(f"{'-'*60}\n")
    
    start_time = time.time()
    success_count = 0
    fail_count = 0
    
    for file_idx, csv_file in enumerate(csv_files, 1):
        print(f"[{file_idx}/{len(csv_files)}] 处理文件: {csv_file.name}")
        
        if clean_and_sort_csv(csv_file):
            success_count += 1
        else:
            fail_count += 1
        
        print()  # 空行分隔
    
    elapsed_time = time.time() - start_time
    
    # 输出总结
    print(f"{'-'*60}\n")
    print(f"{'='*60}")
    print("处理完成！")
    print(f"{'='*60}")
    print(f"总文件数: {len(csv_files):,}")
    print(f"成功处理: {success_count:,}")
    print(f"处理失败: {fail_count:,}")
    print(f"总耗时: {elapsed_time:.1f} 秒 ({elapsed_time/60:.1f} 分钟)")
    if len(csv_files) > 0:
        print(f"平均每个文件: {elapsed_time/len(csv_files):.2f} 秒")
    print(f"{'='*60}\n")


def main():
    print("="*60)
    print("CSV文件数据清洗和排序工具")
    print("功能：")
    print("  1. 删除userId或currTime为空的行")
    print("  2. 按currTime从小到大排序")
    print("  3. 填充空值（longitude、latitude、sog、cog、trueHeading）")
    print("="*60)
    
    # 获取文件夹路径
    if len(sys.argv) > 1:
        # 从命令行参数获取
        folder_path = sys.argv[1].strip().strip('"').strip("'")
    else:
        # 交互式输入
        folder_path = input("\n请输入文件夹路径: ").strip().strip('"').strip("'")
    
    # 检查路径
    if not folder_path:
        print("错误：未提供文件夹路径")
        return
    
    # 确认操作
    print(f"\n将要处理文件夹: {folder_path}")
    print("警告：此操作会修改原文件，请确保已备份！")
    confirm = input("确认继续？(y/n): ").strip().lower()
    
    if confirm != 'y':
        print("操作已取消")
        return
    
    # 执行处理
    process_folder(folder_path)


if __name__ == "__main__":
    main()
