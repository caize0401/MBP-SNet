import csv
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

def flush_buffer(buffer, output_path, header, header_written, max_retries=3):
    """
    将缓冲区中的数据写入文件（不排序，直接写入）
    
    参数:
        buffer: 字典，键为userId，值为行数据列表
        output_path: 输出目录路径
        header: CSV表头
        header_written: 字典，跟踪哪些文件已写入表头
        max_retries: 最大重试次数
    """
    failed_writes = {}  # 记录写入失败的数据，稍后重试
    
    for user_id, rows in buffer.items():
        output_file_path = output_path / f"{user_id}.csv"
        mode = 'a' if header_written.get(user_id, False) else 'w'
        
        # 重试机制
        success = False
        for attempt in range(max_retries):
            try:
                with open(output_file_path, mode, encoding='utf-8', newline='') as f:
                    writer = csv.writer(f)
                    if not header_written.get(user_id, False):
                        writer.writerow(header)
                        header_written[user_id] = True
                    writer.writerows(rows)
                success = True
                break
            except PermissionError as e:
                if attempt < max_retries - 1:
                    # 等待一小段时间后重试
                    time.sleep(0.1 * (attempt + 1))
                else:
                    # 最后一次尝试失败，记录错误但继续处理其他文件
                    print(f"警告：无法写入文件 {output_file_path} (权限错误，已重试{max_retries}次)")
                    failed_writes[user_id] = rows
            except Exception as e:
                # 其他错误也记录但继续
                print(f"警告：写入文件 {output_file_path} 时出错: {e}")
                failed_writes[user_id] = rows
                break
        
        if not success and user_id not in failed_writes:
            failed_writes[user_id] = rows
    
    # 如果有失败的文件，尝试再次写入（可能文件已被释放）
    if failed_writes:
        time.sleep(0.5)  # 等待一小段时间
        for user_id, rows in list(failed_writes.items()):
            output_file_path = output_path / f"{user_id}.csv"
            mode = 'a' if header_written.get(user_id, False) else 'w'
            try:
                with open(output_file_path, mode, encoding='utf-8', newline='') as f:
                    writer = csv.writer(f)
                    if not header_written.get(user_id, False):
                        writer.writerow(header)
                        header_written[user_id] = True
                    writer.writerows(rows)
                del failed_writes[user_id]
            except Exception:
                # 最终失败，记录但继续
                print(f"最终失败：无法写入文件 {output_file_path}，该船舶的部分数据可能丢失")


def process_ais_file(input_file, output_dir, buffer_size=10000):
    """
    处理单个AIS数据文件，按userId分割并生成统计信息
    
    参数:
        input_file: 输入CSV文件路径
        output_dir: 输出目录路径
        buffer_size: 缓冲区大小，达到此大小后刷新到磁盘
    """
    print(f"\n{'='*60}")
    print(f"开始处理文件: {input_file}")
    print(f"输出目录: {output_dir}")
    print(f"缓冲区大小: {buffer_size:,} 行")
    print(f"{'='*60}")
    
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"已创建目录: {output_path}")
    
    # 数据缓冲区：userId -> 行数据列表
    buffer = defaultdict(list)
    header_written = {}  # 跟踪每个文件是否已写入表头
    row_counts = defaultdict(int)
    
    # 统计信息
    total_rows = 0
    unique_ships = set()
    buffer_row_count = 0
    start_time = time.time()
    last_print_time = time.time()
    
    try:
        with open(input_file, 'r', encoding='utf-8', newline='') as f:
            reader = csv.reader(f)
            
            # 读取表头
            header = next(reader)
            print(f"\n表头: {header}")
            
            # 找到userId列的索引
            try:
                user_id_index = header.index('userId')
            except ValueError:
                print("错误：未找到'userId'列")
                print(f"可用列: {header}")
                return None
            
            print(f"userId列索引: {user_id_index}")
            print(f"\n开始处理数据...")
            print(f"{'-'*60}")
            
            # 逐行处理
            for row_num, row in enumerate(reader, start=2):  # 从第2行开始（第1行是表头）
                if len(row) <= user_id_index:
                    continue
                
                user_id = row[user_id_index].strip()
                
                if not user_id:  # 跳过空的userId
                    continue
                
                total_rows += 1
                unique_ships.add(user_id)
                row_counts[user_id] += 1
                buffer_row_count += 1
                
                # 将行添加到缓冲区
                buffer[user_id].append(row)
                
                # 当缓冲区达到指定大小时，刷新到磁盘
                if buffer_row_count >= buffer_size:
                    flush_buffer(buffer, output_path, header, header_written)
                    buffer.clear()
                    buffer_row_count = 0
                
                # 实时打印进度（每5秒或每100万行打印一次）
                current_time = time.time()
                if (total_rows % 1000000 == 0) or (current_time - last_print_time >= 5):
                    elapsed = current_time - start_time
                    rate = total_rows / elapsed if elapsed > 0 else 0
                    print(f"[实时] 已处理: {total_rows:,} 行 | "
                          f"发现船舶: {len(unique_ships):,} 艘 | "
                          f"处理速度: {rate:,.0f} 行/秒 | "
                          f"已用时间: {elapsed:.1f} 秒")
                    last_print_time = current_time
            
            # 处理剩余的缓冲区数据
            if buffer:
                print(f"\n正在写入剩余的缓冲区数据...")
                flush_buffer(buffer, output_path, header, header_written)
                buffer.clear()
    
    except Exception as e:
        print(f"\n处理文件时出错: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    elapsed_total = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"处理完成！")
    print(f"总行数（不包括表头）: {total_rows:,}")
    print(f"唯一船舶数: {len(unique_ships):,}")
    print(f"总耗时: {elapsed_total:.1f} 秒 ({elapsed_total/60:.1f} 分钟)")
    print(f"{'='*60}")
    
    # 生成统计报告
    stats = generate_statistics(row_counts, total_rows, len(unique_ships))
    
    return stats


def generate_statistics(row_counts, total_rows, unique_ships):
    """
    生成统计信息
    
    参数:
        row_counts: 字典，键为userId，值为该船的行数
        total_rows: 总行数
        unique_ships: 唯一船舶数
    """
    if not row_counts:
        return {
            'total_rows': total_rows,
            'unique_ships': unique_ships,
            'min_rows': 0,
            'max_rows': 0,
            'avg_rows': 0,
            'thresholds': {64: 0, 128: 0, 256: 0, 512: 0, 1024: 0}
        }
    
    row_values = list(row_counts.values())
    
    stats = {
        'total_rows': total_rows,
        'unique_ships': unique_ships,
        'min_rows': min(row_values),
        'max_rows': max(row_values),
        'avg_rows': sum(row_values) / len(row_values),
        'thresholds': {}
    }
    
    # 统计行数大于各个阈值的船舶数量
    thresholds = [64, 128, 256, 512, 1024]
    for threshold in thresholds:
        count = sum(1 for rows in row_values if rows > threshold)
        stats['thresholds'][threshold] = count
    
    return stats


def print_statistics_report(file_name, stats):
    """
    打印统计报告
    """
    print("\n" + "="*60)
    print(f"统计报告: {file_name}")
    print("="*60)
    print(f"CSV文件总行数（不包括表头）: {stats['total_rows']:,}")
    print(f"包含船舶总数: {stats['unique_ships']:,}")
    print(f"\n每条船记录行数统计:")
    print(f"  最小行数: {stats['min_rows']:,}")
    print(f"  最大行数: {stats['max_rows']:,}")
    print(f"  平均行数: {stats['avg_rows']:.2f}")
    print(f"\n行数大于指定阈值的船舶数量:")
    for threshold, count in stats['thresholds'].items():
        print(f"  行数 > {threshold:4d}: {count:6,} 艘")
    print("="*60)


def save_statistics_report(file_name, stats, report_file):
    """
    保存统计报告到文件
    """
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("AIS数据分割统计报告\n")
        f.write("="*60 + "\n")
        f.write(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"源文件: {file_name}\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"CSV文件总行数（不包括表头）: {stats['total_rows']:,}\n")
        f.write(f"包含船舶总数: {stats['unique_ships']:,}\n")
        f.write(f"\n每条船记录行数统计:\n")
        f.write(f"  最小行数: {stats['min_rows']:,}\n")
        f.write(f"  最大行数: {stats['max_rows']:,}\n")
        f.write(f"  平均行数: {stats['avg_rows']:.2f}\n")
        f.write(f"\n行数大于指定阈值的船舶数量:\n")
        for threshold, count in stats['thresholds'].items():
            f.write(f"  行数 > {threshold:4d}: {count:6,} 艘\n")
        f.write("\n" + "="*60 + "\n")


def main():
    print("="*60)
    print("AIS数据分割程序 - 按船舶分割")
    print("="*60)
    
    # 获取文件路径
    if len(sys.argv) > 1:
        # 从命令行参数获取
        input_file = sys.argv[1].strip().strip('"').strip("'")
    else:
        # 交互式输入
        input_file = input("\n请输入CSV文件路径: ").strip().strip('"').strip("'")
    
    # 检查文件路径
    if not input_file:
        print("错误：未提供文件路径")
        return
    
    if not os.path.exists(input_file):
        print(f"错误：文件不存在: {input_file}")
        return
    
    # 获取文件所在目录和文件名（不含扩展名）
    input_path = Path(input_file)
    file_dir = input_path.parent
    file_name_without_ext = input_path.stem  # 不含扩展名的文件名
    
    # 创建输出目录（在文件所在目录下创建同名文件夹）
    output_dir = file_dir / file_name_without_ext
    
    print(f"\n输入文件: {input_file}")
    print(f"输出目录: {output_dir}")
    
    # 处理文件
    start_time = time.time()
    stats = process_ais_file(input_file, output_dir)
    
    if stats:
        # 打印统计报告
        print_statistics_report(os.path.basename(input_file), stats)
        
        # 保存统计报告到文件
        report_file = output_dir / "statistics_report.txt"
        save_statistics_report(os.path.basename(input_file), stats, report_file)
        
        print(f"\n统计报告已保存到: {report_file}")
    
    overall_elapsed = time.time() - start_time
    print(f"\n{'#'*60}")
    print(f"# 处理完成！")
    print(f"# 结束时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"# 总耗时: {overall_elapsed:.1f} 秒 ({overall_elapsed/60:.1f} 分钟)")
    print(f"# 输出目录: {output_dir}")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()
