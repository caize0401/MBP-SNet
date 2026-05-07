import pandas as pd
import os

# 文件路径
ningbo_file = r'E:\AIS\AIS参考资料\宁波静态数据库.csv'
energy_file = r'E:\AIS\AIS参考资料\energy2019_2020.csv'
output_file = r'E:\AIS\task1\static_database.csv'

# 读取两个CSV文件
print("正在读取宁波静态数据库...")
ningbo_df = pd.read_csv(ningbo_file, encoding='utf-8')

print("正在读取energy2019_2020数据库...")
energy_df = pd.read_csv(energy_file, encoding='utf-8')

# 检查SHIP_MMSI列是否存在
if 'SHIP_MMSI' not in ningbo_df.columns:
    print("错误：宁波静态数据库中未找到SHIP_MMSI列")
    print("可用列：", list(ningbo_df.columns))
    exit(1)

if 'SHIP_MMSI' not in energy_df.columns:
    print("错误：energy2019_2020数据库中未找到SHIP_MMSI列")
    print("可用列：", list(energy_df.columns))
    exit(1)

# 提取SHIP_MMSI列的值（转换为字符串并去除NaN）
ningbo_mmsi = set(ningbo_df['SHIP_MMSI'].dropna().astype(str))
energy_mmsi = set(energy_df['SHIP_MMSI'].dropna().astype(str))

print(f"\n宁波静态数据库中的MMSI数量: {len(ningbo_mmsi)}")
print(f"energy2019_2020数据库中的MMSI数量: {len(energy_mmsi)}")

# 找出宁波静态数据库中有但energy2019_2020中没有的MMSI
missing_mmsi = ningbo_mmsi - energy_mmsi

print(f"\n宁波静态数据库中有但energy2019_2020中没有的MMSI数量: {len(missing_mmsi)}")

if len(missing_mmsi) == 0:
    print("\n所有宁波静态数据库中的MMSI都在energy2019_2020中存在，无需创建新文件。")
else:
    print(f"\n需要补充的MMSI数量: {len(missing_mmsi)}")
    print("开始创建合并文件...")
    
    # 获取energy2019_2020的列顺序
    energy_columns = list(energy_df.columns)
    
    # 找出宁波静态数据库中需要补充的行（MMSI不在energy中的）
    missing_rows = ningbo_df[ningbo_df['SHIP_MMSI'].astype(str).isin(missing_mmsi)].copy()
    
    print(f"需要补充的行数: {len(missing_rows)}")
    
    # 创建新DataFrame，先复制energy的全部内容
    merged_df = energy_df.copy()
    
    # 对齐列顺序：将宁波数据库的列按照energy的列顺序重新排列
    # 对于宁波数据库中有但energy中没有的列，保留原值
    # 对于energy中有但宁波数据库中没有的列，填充空值
    
    # 创建补充行的DataFrame，按照energy的列顺序
    supplement_rows = pd.DataFrame()
    
    for col in energy_columns:
        if col in missing_rows.columns:
            supplement_rows[col] = missing_rows[col].values
        else:
            # 如果列不存在，填充空值
            supplement_rows[col] = [None] * len(missing_rows)
    
    # 将补充的行追加到合并的DataFrame
    merged_df = pd.concat([merged_df, supplement_rows], ignore_index=True)
    
    # 保存到新文件
    print(f"正在保存到 {output_file}...")
    merged_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    
    print(f"\n完成！已创建文件: {output_file}")
    print(f"合并后总行数: {len(merged_df)}")
    print(f"原始energy行数: {len(energy_df)}")
    print(f"新增行数: {len(supplement_rows)}")

