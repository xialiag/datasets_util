import os
import sys
import json
import shutil
import argparse
import subprocess
import numpy as np
import soundfile as sf
from tqdm import tqdm
from pathlib import Path

# 配置参数
CONFIG = {
    "base_dir": "/root/autodl-tmp/MSST-WebUI",
    "input_dir": "/root/autodl-tmp/MSST-WebUI/input",
    "results_dir": "/root/autodl-tmp/MSST-WebUI/results",
    "tmp_dir": "/root/autodl-tmp/MSST-WebUI/tmp",
    "vocal_model": {
        "config": "configs/vocal_models/model_bs_roformer_ep_368_sdr_12.9628.yaml",
        "checkpoint": "pretrain/vocal_models/model_bs_roformer_ep_368_sdr_12.9628.ckpt"
    },
    "deverb_model": {
        "config": "configs/single_stem_models/deverb_bs_roformer_8_256dim_8depth.yaml",
        "checkpoint": "pretrain/single_stem_models/deverb_bs_roformer_8_256dim_8depth.ckpt"
    },
    "denoise_model": {
        "config": "configs/denoise_models/denoise_mel_band_roformer_aufr33_sdr_27.9959.yaml",
        "checkpoint": "pretrain/denoise_models/denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt"
    },
    "bandit_model": {
        "config": "configs/bandit_models/model_bandit_plus_dnr_sdr_11.47.yaml",
        "checkpoint": "pretrain/bandit_models/model_bandit_plus_dnr_sdr_11.47.ckpt"
    },
    "rms_threshold": 0.01,  # 噪声检测阈值
    "output_json": "audio_analysis_results.json"
}

def clean_directory(dir_path):
    """清空目录但不删除目录本身"""
    for item in Path(dir_path).glob('*'):
        if item.is_file():
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item)

def calculate_rms(audio_path):
    """计算音频文件的RMS值"""
    try:
        data, samplerate = sf.read(audio_path)
        if len(data.shape) > 1:  # 多声道转单声道
            data = np.mean(data, axis=1)
        return np.sqrt(np.mean(data**2))
    except Exception as e:
        print(f"Error processing {audio_path}: {str(e)}")
        return None

def run_model(model_type, config_path, checkpoint, input_folder, store_dir, device_ids=0, output_format="wav", extra_args=None):
    """运行指定模型"""
    cmd = [
        "python", "msst_inference.py",
        "--model_type", model_type,
        "--config_path", config_path,
        "--start_check_point", checkpoint,
        "--input_folder", input_folder,
        "--store_dir", store_dir,
        "--device_ids", str(device_ids),
        "--output_format", output_format
    ]
    
    if extra_args:
        cmd.extend(extra_args)
    
    result = subprocess.run(cmd, cwd=CONFIG["base_dir"], capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"Error running model {checkpoint}:")
        print(result.stderr)
    return result.returncode == 0

def process_audio_file(src_audio, results):
    """处理单个音频文件"""
    file_id = Path(src_audio).stem
    result_entry = {
        "original_file": str(src_audio),
        "is_clean": False,
        "noise_rms": None,
        "noise_types": [],
        "processed_files": []
    }

    # 清理工作目录
    clean_directory(CONFIG["input_dir"])
    clean_directory(CONFIG["results_dir"])
    clean_directory(CONFIG["tmp_dir"])

    # 复制原始文件到输入目录
    shutil.copy(src_audio, CONFIG["input_dir"])

    # 步骤1: 基础人声分离
    print(f"Processing {file_id}: Vocal separation...")
    vocal_args = ["--extract_instrumental"]
    success = run_model(
        model_type="bs_roformer",
        config_path=CONFIG["vocal_model"]["config"],
        checkpoint=CONFIG["vocal_model"]["checkpoint"],
        input_folder="input",
        store_dir="results",
        extra_args=vocal_args
    )
    if not success:
        results[file_id] = result_entry
        return
    
    # 查找分离结果
    vocal_file = None
    noise_file = None
    for f in Path(CONFIG["results_dir"]).iterdir():
        if "_vocals" in f.name:
            vocal_file = f
        elif "_instrumental" in f.name or "_no_vocals" in f.name:
            noise_file = f
    
    if not noise_file:
        print(f"No noise file found for {file_id}")
        results[file_id] = result_entry
        return

    # 记录文件路径
    result_entry["processed_files"].append({
        "type": "base_separation",
        "vocal": str(vocal_file) if vocal_file else None,
        "noise": str(noise_file)
    })

    # 步骤2: 噪声检测
    noise_rms = calculate_rms(noise_file)
    result_entry["noise_rms"] = noise_rms
    
    # 初步检查噪声水平
    if noise_rms is not None and noise_rms < CONFIG["rms_threshold"]:
        result_entry["is_clean"] = True
        result_entry["noise_types"].append("no_detectable_noise")
    else:
        # 步骤3: 高级噪声检测
        clean_directory(CONFIG["tmp_dir"])
        shutil.copy(noise_file, CONFIG["tmp_dir"])
        
        # 运行Bandit模型检测生活噪音
        print(f"Processing {file_id}: Bandit noise detection...")
        bandit_args = ["--target_stem", "noise"]
        if run_model(
            model_type="bandit",
            config_path=CONFIG["bandit_model"]["config"],
            checkpoint=CONFIG["bandit_model"]["checkpoint"],
            input_folder="tmp",
            store_dir="results",
            extra_args=bandit_args
        ):
            bandit_noise_file = next(Path(CONFIG["results_dir"]).glob("*_noise.*"), None)
            if bandit_noise_file:
                bandit_rms = calculate_rms(bandit_noise_file)
                if bandit_rms and bandit_rms > CONFIG["rms_threshold"]:
                    result_entry["noise_types"].append("life_noise")
        
        # 运行去混响模型
        print(f"Processing {file_id}: De-reverberation...")
        clean_directory(CONFIG["tmp_dir"])
        shutil.copy(vocal_file, CONFIG["tmp_dir"])
        if run_model(
            model_type="bs_roformer",
            config_path=CONFIG["deverb_model"]["config"],
            checkpoint=CONFIG["deverb_model"]["checkpoint"],
            input_folder="tmp",
            store_dir="results"
        ):
            deverb_file = next(Path(CONFIG["results_dir"]).glob("*_noreverb.*"), None)
            if deverb_file:
                result_entry["processed_files"].append({
                    "type": "deverberated_vocal",
                    "file": str(deverb_file)
                })

    # 最终判断
    if not result_entry["noise_types"] and result_entry["noise_rms"] < CONFIG["rms_threshold"]:
        result_entry["is_clean"] = True
    
    results[file_id] = result_entry

def main(source_dir):
    """主处理函数"""
    # 准备目录
    for d in [CONFIG["input_dir"], CONFIG["results_dir"], CONFIG["tmp_dir"]]:
        os.makedirs(d, exist_ok=True)
    
    # 获取所有音频文件
    audio_files = list(Path(source_dir).glob("*.m4a"))
    if not audio_files:
        print(f"No M4A files found in {source_dir}")
        return
    
    # 处理所有文件
    results = {}
    for audio_file in tqdm(audio_files, desc="Processing audio files"):
        process_audio_file(audio_file, results)
        
        # 每处理10个文件保存一次进度
        if len(results) % 10 == 0:
            with open(CONFIG["output_json"], "w") as f:
                json.dump(results, f, indent=2)
    
    # 保存最终结果
    with open(CONFIG["output_json"], "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"Processing complete. Results saved to {CONFIG['output_json']}")
    
    # 生成纯净文件列表
    clean_files = [k for k, v in results.items() if v["is_clean"]]
    print(f"Found {len(clean_files)} clean audio files out of {len(audio_files)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audio purity detection pipeline")
    parser.add_argument("source_dir", help="Directory containing M4A audio files")
    args = parser.parse_args()
    
    main(args.source_dir)