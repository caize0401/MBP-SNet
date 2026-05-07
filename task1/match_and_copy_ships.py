import csv
import os
import sys
import shutil
from pathlib import Path

def load_ship_database(db_file):
    """
    加载船舶静态数据库
    
    参数:
        db_file: 数据库CSV文件路径
    
    返回:
        ship_dict: 字典，键为SHIP_MMSI（字符串），值为包含SHIP_MMSI和SHIP_TYPE_CODE的字典
    """
    ship_dict = {}
    
    if not os.path.exists(db_file):
        print(f"错误：数据库文件不存在: {db_file}")
        return None
    
    print(f"正在加载船舶数据库: {db_file}...")
    
    try:
        with open(db_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            # 检查必要的列
            if 'SHIP_MMSI' not in reader.fieldnames:
                print("错误：数据库文件中未找到'SHIP_MMSI'列")
                return None
            
            if 'SHIP_TYPE_CODE' not in reader.fieldnames:
                print("错误：数据库文件中未找到'SHIP_TYPE_CODE'列")
                return None
            
            # 读取数据
            count = 0
            for row in reader:
                mmsi = str(row.get('SHIP_MMSI', '')).strip()
                if mmsi:  # 只处理非空的MMSI
                    ship_dict[mmsi] = {
                        'SHIP_MMSI': mmsi,
                        'SHIP_TYPE_CODE': str(row.get('SHIP_TYPE_CODE', '')).strip()
                    }
                    count += 1
            
            print(f"  加载完成，共 {count:,} 艘船舶")
            return ship_dict
    
    except Exception as e:
        print(f"加载数据库时出错: {e}")
        import traceback
        traceback.print_exc()
        return None


def match_and_copy_files(source_folder, target_folder, ship_dict):
    """
    匹配CSV文件名与MMSI，复制匹配的文件
    
    参数:
        source_folder: 源文件夹路径
        target_folder: 目标文件夹路径
        ship_dict: 船舶数据库字典
    """
    source_path = Path(source_folder)
    target_path = Path(target_folder)
    
    if not source_path.exists():
        print(f"错误：源文件夹不存在: {source_folder}")
        return False
    
    if not source_path.is_dir():
        print(f"错误：源路径不是文件夹: {source_folder}")
        return False
    
    # 创建目标文件夹
    target_path.mkdir(parents=True, exist_ok=True)
    print(f"目标文件夹: {target_path}")
    
    # 查找所有CSV文件
    csv_files = list(source_path.glob("*.csv"))
    
    if not csv_files:
        print("源文件夹中未找到CSV文件")
        return False
    
    print(f"\n找到 {len(csv_files):,} 个CSV文件")
    print(f"开始匹配和复制...\n")
    print(f"{'-'*60}\n")
    
    matched_ships = {}  # 存储匹配上的船舶信息
    copied_count = 0
    not_matched_count = 0
    
    for file_idx, csv_file in enumerate(csv_files, 1):
        # 获取文件名（不含扩展名）作为MMSI
        file_name_without_ext = csv_file.stem
        
        # 在船舶数据库中查找
        if file_name_without_ext in ship_dict:
            # 匹配成功，复制文件
            target_file = target_path / csv_file.name
            
            try:
                shutil.copy2(csv_file, target_file)
                matched_ships[file_name_without_ext] = ship_dict[file_name_without_ext]
                copied_count += 1
                
                if file_idx % 100 == 0 or copied_count <= 10:
                    print(f"  [{file_idx}/{len(csv_files)}] 匹配: {csv_file.name} -> 已复制")
            except Exception as e:
                print(f"  [{file_idx}/{len(csv_files)}] 匹配: {csv_file.name} -> 复制失败: {e}")
        else:
            not_matched_count += 1
            # 只显示前10个未匹配的文件
            if not_matched_count <= 10:
                print(f"  [{file_idx}/{len(csv_files)}] 未匹配: {csv_file.name}")
    
    print(f"\n{'-'*60}\n")
    print(f"匹配完成！")
    print(f"  总文件数: {len(csv_files):,}")
    print(f"  匹配成功: {copied_count:,}")
    print(f"  未匹配: {not_matched_count:,}")
    
    # 创建"船舶类型.csv"文件
    if matched_ships:
        ship_type_file = target_path / "船舶类型.csv"
        print(f"\n正在创建船舶类型文件: {ship_type_file}")
        
        try:
            with open(ship_type_file, 'w', encoding='utf-8-sig', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['SHIP_MMSI', 'SHIP_TYPE_CODE'])
                writer.writeheader()
                
                # 按MMSI排序后写入
                sorted_ships = sorted(matched_ships.items(), key=lambda x: x[0])
                for mmsi, ship_info in sorted_ships:
                    writer.writerow(ship_info)
            
            print(f"  ✓ 创建成功，共 {len(matched_ships):,} 条记录")
        except Exception as e:
            print(f"  ✗ 创建失败: {e}")
            return False
    
    return True


def main():
    print("="*60)
    print("船舶CSV文件匹配和复制工具")
    print("根据MMSI匹配CSV文件名，复制匹配的文件")
    print("="*60)
    
    # 船舶数据库路径
    ship_db_file = r"E:\AIS\AIS参考资料\energy2019_2020.csv"
    
    # 加载船舶数据库
    ship_dict = load_ship_database(ship_db_file)
    
    if ship_dict is None:
        print("无法加载船舶数据库，程序退出")
        return
    
    print(f"\n船舶数据库中共有 {len(ship_dict):,} 个MMSI可用于匹配\n")
    
    # 获取源文件夹路径
    if len(sys.argv) > 1:
        source_folder = sys.argv[1].strip().strip('"').strip("'")
    else:
        source_folder = input("请输入源文件夹路径（包含CSV文件）: ").strip().strip('"').strip("'")
    
    if not source_folder:
        print("错误：未提供源文件夹路径")
        return
    
    # 获取目标文件夹路径
    if len(sys.argv) > 2:
        target_folder = sys.argv[2].strip().strip('"').strip("'")
    else:
        target_folder = input("请输入目标文件夹路径（如果不存在将创建）: ").strip().strip('"').strip("'")
    
    if not target_folder:
        print("错误：未提供目标文件夹路径")
        return
    
    # 确认操作
    print(f"\n源文件夹: {source_folder}")
    print(f"目标文件夹: {target_folder}")
    print(f"船舶数据库: {ship_db_file}")
    confirm = input("\n确认继续？(y/n): ").strip().lower()
    
    if confirm != 'y':
        print("操作已取消")
        return
    
    # 执行匹配和复制
    print(f"\n{'='*60}")
    success = match_and_copy_files(source_folder, target_folder, ship_dict)
    
    if success:
        print(f"\n{'='*60}")
        print("处理完成！")
        print(f"{'='*60}\n")
    else:
        print(f"\n处理过程中出现错误\n")


if __name__ == "__main__":
    main()













