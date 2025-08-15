#!/usr/bin/env python3
"""
纯净音频筛选工具
功能：从result.json中筛选bgm/keyboard/mouse/knock均为0的音频，复制到目标目录
"""

import os
import json
import shutil
import argparse

def filter_pure_audios(json_path, target_dir):
    """主处理函数"""
    # 读取结果文件
    with open(json_path, 'r') as f:
        results = json.load(f)
    
    # 创建目标目录
    os.makedirs(target_dir, exist_ok=True)
    
    pure_files = []
    for filepath, data in results.items():
        # 检查是否为纯净音频
        if all(data.get(key, 1) == 0 for key in ['bgm', 'keyboard', 'mouse', 'knock']):
            # 排除包含错误的文件
            if 'error' not in data:
                pure_files.append(filepath)
    
    print(f"发现 {len(pure_files)} 个纯净音频文件")
    
    # 复制文件
    copied_count = 0
    for src_path in pure_files:
        try:
            filename = os.path.basename(src_path)
            dst_path = os.path.join(target_dir, filename)
            
            # 处理文件名冲突
            counter = 1
            while os.path.exists(dst_path):
                name, ext = os.path.splitext(filename)
                dst_path = os.path.join(target_dir, f"{name}_{counter}{ext}")
                counter += 1
            
            shutil.copy2(src_path, dst_path)
            copied_count += 1
        except Exception as e:
            print(f"复制失败 {src_path} -> {dst_path}: {str(e)}")
    
    print(f"成功复制 {copied_count}/{len(pure_files)} 个文件到 {target_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='纯净音频筛选工具')
    parser.add_argument('--input', required=True, help='result.json 文件路径')
    parser.add_argument('--output', required=True, help='纯净音频输出目录')
    args = parser.parse_args()

    print("="*40)
    print("纯净音频筛选开始")
    print(f"结果文件: {args.input}")
    print(f"输出目录: {args.output}")
    print("="*40)
    
    filter_pure_audios(args.input, args.output)

    print("="*40)
    print("处理完成！")
    print("="*40)