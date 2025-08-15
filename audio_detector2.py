#!/usr/bin/env python3
"""
增强版音频检测器 - 改进BGM检测能力
"""

import os
import json
import argparse
import multiprocessing
import numpy as np
import pandas as pd
from pydub import AudioSegment
import tensorflow as tf
import tensorflow_hub as hub
import librosa
from tqdm import tqdm
import traceback
import noisereduce as nr
import soundfile as sf

# 配置参数
MODEL_DIR = "/root/autodl-tmp/yamnet"
CLASS_MAP_URL = "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"

# 全局变量
_MODEL = None
_CLASS_NAMES = None

# 目标检测类别映射
TARGET_CLASSES = {
    'Music': 'bgm',
    'Keyboard typing': 'keyboard',
    'Mouse click': 'mouse',
    'Knock': 'knock',
    'Background music': 'bgm',  # 额外添加的音乐相关标签
    'Singing': 'bgm',
    'Humming': 'bgm',
    'Melody': 'bgm'
}

def download_model():
    """自动下载模型和类别映射表"""
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR, exist_ok=True)
        print("正在下载YAMNet模型...")
        model = hub.load('https://tfhub.dev/google/yamnet/1')
        tf.saved_model.save(model, MODEL_DIR)
        
    if not os.path.exists(f"{MODEL_DIR}/class_map.csv"):
        print("正在下载类别映射表...")
        class_df = pd.read_csv(CLASS_MAP_URL)
        class_df.to_csv(f"{MODEL_DIR}/class_map.csv", index=False)

def load_class_names():
    """加载类别名称"""
    class_df = pd.read_csv(f"{MODEL_DIR}/class_map.csv")
    return class_df['display_name'].tolist()

def init_worker(process_id):
    """修复后的初始化函数"""
    global _MODEL, _CLASS_NAMES
    try:
        # 简化GPU配置
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            tf.config.experimental.set_memory_growth(gpus[0], True)
            print(f"[Process {process_id}] 已启用GPU内存动态增长")
        
        # 加载模型和类别
        _MODEL = tf.saved_model.load(MODEL_DIR)
        _CLASS_NAMES = load_class_names()
        
        print(f"[Process {process_id}] 初始化成功！已加载{len(_CLASS_NAMES)}个类别")
        
    except Exception as e:
        print(f"[Process {process_id}] 初始化失败: {str(e)}")
        traceback.print_exc()
        raise

def preprocess_audio(audio_segment):
    """增强的音频预处理"""
    # 转为单声道
    audio = audio_segment.set_channels(1)
    
    # 标准化采样率
    audio = audio.set_frame_rate(16000)
    
    # 获取PCM样本
    samples = np.array(audio.get_array_of_samples()).astype(np.float32) / 32768.0
    
    # 降噪处理
    try:
        reduced_noise = nr.reduce_noise(y=samples, sr=16000, stationary=True)
        return reduced_noise
    except Exception as e:
        print(f"降噪失败: {str(e)}，使用原始音频")
        return samples

def detect_bgm(samples, scores, args):
    """增强的BGM检测方法"""
    bgm_score = 0
    bgm_detected = False
    
    # 方法1: 使用YAMNet的原始检测
    for frame_scores in scores:
        # 检查所有音乐相关类别
        for cls in ['Music', 'Background music', 'Singing', 'Humming', 'Melody']:
            if cls in _CLASS_NAMES:
                idx = _CLASS_NAMES.index(cls)
                score = frame_scores[idx]
                if score > args.bgm_threshold and score > bgm_score:
                    bgm_score = score
                    bgm_detected = True
    
    # 方法2: 频谱分析检测持续音乐
    if not bgm_detected:
        # 计算频谱质心
        spectral_centroids = librosa.feature.spectral_centroid(y=samples, sr=16000)[0]
        spectral_centroid_mean = np.mean(spectral_centroids)
        
        # 计算频谱平坦度
        spectral_flatness = librosa.feature.spectral_flatness(y=samples)[0]
        flatness_mean = np.mean(spectral_flatness)
        
        # 检测特征：音乐通常有稳定的频谱质心和中等的频谱平坦度
        if 1000 < spectral_centroid_mean < 4000 and 0.1 < flatness_mean < 0.6:
            bgm_detected = True
    
    # 方法3: 节奏分析
    if not bgm_detected and len(samples) > 16000 * 5:  # 只对长于5秒的音频进行节奏分析
        try:
            onset_env = librosa.onset.onset_strength(y=samples, sr=16000)
            tempo = librosa.beat.tempo(onset_envelope=onset_env, sr=16000)[0]
            # 有节奏的音频通常在60-180 BPM之间
            if 60 < tempo < 180:
                bgm_detected = True
        except:
            pass
    
    return bgm_detected, bgm_score

def validate_mouse_click(samples, args):
    """鼠标点击声二次验证"""
    frame_length = 512
    energy = librosa.feature.rms(y=samples, frame_length=frame_length)[0]
    duration = len(samples) / 16000
    
    max_energy = np.max(energy)
    peak_count = np.sum(energy > args.mouse_energy_thresh)
    
    return (max_energy > args.mouse_energy_thresh) and \
           (duration < 0.5) and \
           (peak_count <= 2)

def analyze_audio(file_path, args):
    """增强的音频分析核心函数"""
    try:
        if not os.path.exists(file_path):
            print(f"文件不存在: {file_path}")
            return {"path": file_path, "error": "文件不存在"}
        
        # 获取文件大小
        file_size = os.path.getsize(file_path)
        if file_size < 1024:  # 小于1KB的文件跳过
            return {"path": file_path, "error": "文件过小"}
        
        # 预处理
        audio = AudioSegment.from_file(file_path)
        samples = preprocess_audio(audio)
        
        # 模型推理
        scores, _, _ = _MODEL(samples)
        
        # 初始化结果
        results = {
            "path": file_path,  # 保持原始路径
            "duration": len(audio)/1000,
            "bgm": 0,
            "bgm_score": 0.0,  # 记录BGM检测分数
            "keyboard": 0,
            "mouse": 0,
            "knock": 0
        }
        
        # 增强的BGM检测
        bgm_detected, bgm_score = detect_bgm(samples, scores, args)
        if bgm_detected:
            results["bgm"] = 1
            results["bgm_score"] = float(bgm_score)
        
        # 其他噪音检测
        for frame_scores in scores:
            pred_idx = np.argmax(frame_scores)
            class_name = _CLASS_NAMES[pred_idx]
            score = frame_scores[pred_idx]
            
            if class_name in TARGET_CLASSES and score > args.threshold:
                field = TARGET_CLASSES[class_name]
                
                # 确保不会覆盖BGM检测结果
                if field != 'bgm' or not bgm_detected:
                    results[field] = 1
                
                # 鼠标点击二次验证
                if class_name == 'Mouse click' and not validate_mouse_click(samples, args):
                    results[field] = 0

        return results
        
    except Exception as e:
        print(f"处理文件失败 {file_path}: {str(e)}")
        traceback.print_exc()
        return {"path": file_path, "error": str(e)}

def process_task(args):
    """任务包装器"""
    file_path, task_args, process_id = args
    return analyze_audio(file_path, task_args)

def find_audio_files(input_dir):
    """递归查找所有音频文件"""
    audio_files = []
    total_files = 0
    valid_files = 0
    
    print(f"开始扫描目录: {input_dir}")
    for root, _, files in os.walk(input_dir):
        total_files += len(files)
        for file in files:
            file_path = os.path.join(root, file)
            ext = os.path.splitext(file_path)[1].lower()
            if ext in ['.wav', '.mp3', '.ogg', '.flac', '.m4a', '.aac', '.wma']:
                audio_files.append(file_path)
                valid_files += 1
    
    print(f"扫描完成: 共发现 {total_files} 个文件，其中 {valid_files} 个是支持的音频文件")
    return audio_files

def main():
    # 自动下载模型
    download_model()
    
    # 参数解析
    parser = argparse.ArgumentParser(description="增强版音频噪音检测器")
    parser.add_argument("--input_dir", required=True, help="输入音频目录")
    parser.add_argument("--output", default="/root/result.json", help="输出JSON路径")
    parser.add_argument("--processes", type=int, default=2, 
                       help="并行进程数（建议等于GPU数量）")
    parser.add_argument("--threshold", type=float, default=0.12,
                       help="基础检测阈值（0-1）")
    parser.add_argument("--bgm_threshold", type=float, default=0.10,
                       help="BGM检测阈值（0-1），建议设置较低值")
    parser.add_argument("--mouse_energy_thresh", type=float, default=0.08,
                       help="鼠标点击能量阈值（0-1）")
    parser.add_argument("--min_duration", type=float, default=1.0,
                       help="最小处理时长（秒），短于此值的文件将被跳过")
    args = parser.parse_args()

    # 确保输入目录存在
    if not os.path.exists(args.input_dir):
        print(f"错误：输入目录不存在: {args.input_dir}")
        return
    
    # 结果文件处理
    results = {}
    if os.path.exists(args.output):
        try:
            with open(args.output, 'r') as f:
                results = json.load(f)
            print(f"已加载历史记录：{len(results)}条")
        except:
            print("警告：结果文件损坏，已重置")
            try:
                os.remove(args.output)
            except:
                pass

    # 查找所有音频文件
    all_files = find_audio_files(os.path.abspath(args.input_dir))
    
    # 筛选未处理文件
    todo_files = [f for f in all_files if f not in results]
    
    if not todo_files:
        print("所有文件已处理完成，没有新的待处理文件")
        return

    print(f"发现 {len(todo_files)} 个待处理文件")
    print("示例文件:", todo_files[:3])

    # 多进程处理
    with multiprocessing.Pool(
        processes=args.processes,
        initializer=init_worker,
        initargs=(os.getpid(),)
    ) as pool:
        task_args = [(path, args, i%args.processes) for i, path in enumerate(todo_files)]
        
        with tqdm(total=len(todo_files), desc="处理进度") as pbar:
            try:
                for result in pool.imap_unordered(process_task, task_args):
                    # 跳过过短的音频
                    if 'duration' in result and result['duration'] < args.min_duration:
                        result['error'] = f"音频过短 (<{args.min_duration}秒)"
                    
                    results[result["path"]] = result
                    
                    # 每处理10个文件保存一次
                    if pbar.n % 10 == 0:
                        with open(args.output, 'w') as f:
                            json.dump(results, f, indent=2, ensure_ascii=False)
                    
                    pbar.update(1)
            except KeyboardInterrupt:
                print("\n用户中断，正在保存当前进度...")
            except Exception as e:
                print(f"处理过程中发生错误: {str(e)}")
                traceback.print_exc()
            
            # 最终保存
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"处理完成！结果已保存至 {args.output}")

if __name__ == "__main__":
    print("="*50)
    print("增强版音频检测器启动 - 改进BGM检测能力")
    print("="*50)
    
    # 环境配置
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
    
    # 显式设置GPU（可选）
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    
    main()