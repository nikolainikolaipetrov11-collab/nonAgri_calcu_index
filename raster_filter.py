# -*- coding: utf-8 -*-
"""
矢量细碎图斑过滤工具
提供针对农用地要素可能存在的地块对象矢量细碎问题，
在矢量数据后处理模块中提供过滤特定面积细小对象的工具，根据设定的对象面积阈值，过滤掉过小的地块对象矢量。
"""
import os
import argparse
import warnings
from datetime import datetime
warnings.filterwarnings("ignore")

try:
    import geopandas as gpd
    import pandas as pd
except ImportError:
    print("错误: 需要安装 geopandas 和 pandas 库")
    print("请运行: pip install geopandas pandas")
    import sys
    sys.exit(1)


def read_vector_file(input_file):
    """
    读取矢量文件
    支持格式: .shp
    返回 GeoDataFrame
    """
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"输入文件不存在: {input_file}")
    
    file_ext = os.path.splitext(input_file)[1].lower()
    
    if file_ext != '.shp':
        raise ValueError(f"不支持的文件格式: {file_ext}，请使用 .shp")
    
    gdf = gpd.read_file(input_file)
    return gdf


def calculate_area(gdf):
    """
    计算图斑面积（平方米）
    参数:
        gdf: GeoDataFrame
    返回:
        添加了面积列的 GeoDataFrame
    """
    gdf = gdf.copy()
    
    # 确保坐标系是投影坐标系（用于计算面积）
    if gdf.crs is None:
        print("警告: 矢量文件没有坐标系信息，假设为 WGS84 (EPSG:4326)")
        gdf.set_crs('EPSG:4326', inplace=True)
    
    # 如果是地理坐标系，需要转换为投影坐标系来计算面积
    if gdf.crs.is_geographic:
        # 使用 UTM 投影（根据数据的中心点选择合适的 UTM 带）
        bounds = gdf.total_bounds
        center_lon = (bounds[0] + bounds[2]) / 2
        # 计算 UTM 带号
        utm_zone = int((center_lon + 180) / 6) + 1
        # 根据中心纬度确定是北半球还是南半球
        center_lat = (bounds[1] + bounds[3]) / 2
        if center_lat >= 0:
            epsg_code = 32600 + utm_zone
        else:
            epsg_code = 32700 + utm_zone
        gdf_projected = gdf.to_crs(epsg=epsg_code)
    else:
        gdf_projected = gdf
    
    # 计算面积（平方米）
    gdf['area'] = gdf_projected.geometry.area
    
    return gdf


def filter_small_patches(gdf, area_threshold, log_entries=None):
    """
    过滤掉面积小于阈值的图斑
    参数:
        gdf: GeoDataFrame
        area_threshold: 面积阈值（平方米）
        log_entries: 日志条目列表（用于记录被过滤的图斑）
    返回:
        过滤后的 GeoDataFrame 和日志条目列表
    """
    if log_entries is None:
        log_entries = []
    
    # 确保有面积列
    if 'area' not in gdf.columns:
        gdf = calculate_area(gdf)
    
    # 记录被过滤的图斑
    filtered_mask = gdf['area'] < area_threshold
    filtered_count = filtered_mask.sum()
    
    if filtered_count > 0:
        filtered_gdf = gdf[filtered_mask]
        for idx, row in filtered_gdf.iterrows():
            log_entries.append({
                'type': 'filtered',
                'index': idx,
                'area': row['area']
            })
    
    # 保留面积大于等于阈值的图斑
    gdf_filtered = gdf[~filtered_mask].copy()
    
    return gdf_filtered, log_entries


def save_vector_file(gdf, output_file):
    """
    保存矢量文件
    支持格式: .shp
    """
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    file_ext = os.path.splitext(output_file)[1].lower()
    
    if file_ext != '.shp':
        raise ValueError(f"不支持的输出文件格式: {file_ext}，请使用 .shp")
    
    gdf.to_file(output_file, driver='ESRI Shapefile', encoding='utf-8')


def raster_filter_main(input_file, output_file, area_threshold):
    """
    矢量细碎图斑过滤主函数
    参数:
        input_file: 输入矢量文件路径 (.shp)
        output_file: 输出矢量文件路径 (.shp)
        area_threshold: 面积阈值（平方米）
    """
    # 初始化日志列表
    all_log_entries = []
    
    print("=" * 60)
    print("矢量细碎图斑过滤工具")
    print("=" * 60)
    print()
    
    # 读取矢量文件
    print(f"正在读取矢量文件: {input_file}")
    try:
        gdf = read_vector_file(input_file)
        print(f"原始图斑数量: {len(gdf)}")
        print(f"坐标系: {gdf.crs if gdf.crs else '未定义'}")
        print()
    except Exception as e:
        print(f"错误: 读取文件失败 - {str(e)}")
        return
    
    # 计算面积
    print("=" * 60)
    print("步骤1: 计算图斑面积")
    print("=" * 60)
    gdf = calculate_area(gdf)
    
    # 统计面积信息
    area_stats = gdf['area'].describe()
    print(f"面积统计 (平方米):")
    print(f"  最小值: {area_stats['min']:.4f}")
    print(f"  最大值: {area_stats['max']:.4f}")
    print(f"  平均值: {area_stats['mean']:.4f}")
    print(f"  中位数: {area_stats['50%']:.4f}")
    print()
    
    # 过滤小图斑
    print("=" * 60)
    print(f"步骤2: 过滤面积小于 {area_threshold} 平方米的图斑")
    print("=" * 60)
    
    gdf_filtered, log_entries = filter_small_patches(
        gdf, area_threshold, all_log_entries
    )
    
    filtered_count = len(gdf) - len(gdf_filtered)
    remaining_count = len(gdf_filtered)
    
    print(f"过滤前图斑数量: {len(gdf)}")
    print(f"过滤后图斑数量: {remaining_count}")
    print(f"已过滤图斑数量: {filtered_count}")
    if len(gdf) > 0:
        filter_rate = filtered_count / len(gdf) * 100
        print(f"过滤比例: {filter_rate:.2f}%")
    print()
    
    # 保存结果
    print("=" * 60)
    print("步骤3: 保存结果")
    print("=" * 60)
    try:
        save_vector_file(gdf_filtered, output_file)
        print(f"结果已保存到: {output_file}")
        print()
    except Exception as e:
        print(f"错误: 保存文件失败 - {str(e)}")
        return
    
    # 保存日志文件
    log_file = os.path.join(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', 'filter_log.txt')
    try:
        with open(log_file, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("矢量细碎图斑过滤运行日志\n")
            f.write("=" * 60 + "\n")
            f.write(f"输入文件: {input_file}\n")
            f.write(f"输出文件: {output_file}\n")
            f.write(f"面积阈值: {area_threshold} 平方米\n")
            f.write(f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"原始图斑数量: {len(gdf)}\n")
            f.write(f"过滤后图斑数量: {remaining_count}\n")
            f.write(f"已过滤图斑数量: {filtered_count}\n")
            if len(gdf) > 0:
                f.write(f"过滤比例: {filter_rate:.2f}%\n")
            f.write("\n")
            
            if log_entries:
                f.write("被过滤的图斑记录:\n")
                f.write("-" * 60 + "\n")
                for log in log_entries:
                    f.write(f"索引 {log['index']}: 面积 = {log['area']:.4f} 平方米\n")
                f.write(f"\n共过滤 {len(log_entries)} 个图斑\n\n")
            else:
                f.write("未发现需要过滤的图斑\n")
            
            f.write("=" * 60 + "\n")
        
        print(f"运行日志已保存到: {log_file}")
        print()
    except Exception as e:
        print(f"警告: 保存日志文件失败 - {str(e)}")
    
    print("=" * 60)
    print("矢量图斑过滤完成！")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="矢量细碎图斑过滤工具 - 根据面积阈值过滤掉过小的地块对象矢量",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python raster_filter.py -i input.shp -o output.shp -t 10
  python raster_filter.py -i data.shp -o filtered.shp -t 2
        """
    )
    
    parser.add_argument('-i', '--input', required=True, 
                       help='输入矢量文件路径 (.shp)')
    parser.add_argument('-o', '--output', required=True, 
                       help='输出矢量文件路径 (.shp)')
    parser.add_argument('-t', '--threshold', type=float, required=True,
                       help='面积阈值（平方米），小于此值的图斑将被过滤')
    
    args = parser.parse_args()
    
    # 验证输入文件
    if not os.path.exists(args.input):
        print(f"错误: 输入文件不存在: {args.input}")
        return
    
    raster_filter_main(
        input_file=args.input,
        output_file=args.output,
        area_threshold=args.threshold
    )


if __name__ == '__main__':
    main()
