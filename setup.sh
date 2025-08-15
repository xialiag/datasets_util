#!/bin/bash
# 一键环境配置脚本

# 安装系统依赖
apt-get update && apt-get install -y \
    ffmpeg \
    libsndfile1 \
    parallel  # 用于并行处理

# 安装Python依赖
pip install tensorflow-gpu==2.10.0 \
    tensorflow_hub==0.12.0 \
    pydub==0.25.1 \
    tqdm==4.64.1 \
    numpy==1.23.5 \
    pandas==1.5.3 \
    librosa==0.9.2 \
    soundfile==0.12.1
#2
pip install noisereduce soundfile
#3
pip install webrtcvad resampy musicnn