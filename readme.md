SkyGuard.
A drone detection system.

Find the best.pt on https://drive.google.com/file/d/1O_r1fPU53s1wvmW7EDEtE1hNk7rbmZjd/view?usp=sharing

<div style="border: 2px solid #00ADB5; border-radius: 10px; padding: 15px; background-color: #222831; color: #EEEEEE;">
<b>💡 Pro Tip:</b> Use <code>venv</code> to isolate dependencies and avoid package conflicts.
</div>
steps to install and run:
    1. Pull the repo
    2. Download the best.pt
    3. Install requirements (Venv recommended)
        python -m venv .venv
        .\.venv\Scripts\Activate.ps1
        pip install --upgrade pip wheel setuptools
        pip install -r requirements.txt
    
    4. IF you have NVIDIA GPU 
        pip uninstall torch torchvision torchaudio -y
        pip install torch==2.4.1+cu121 torchvision==0.19.1+cu121 torchaudio==2.4.1+cu121 -f https://download.pytorch.org/whl/torch_stable.html

    5. For phone functionality(optional):
        in CMD: winget install "FFmpeg (Essentials Build)"
        Install ADB platform tools : https://developer.android.com/tools/releases/platform-tools
                                                            or
        winget install --id Google.PlatformTools
        finally connect your phone to USB

    6. Run the server
        uvicorn server:app --host 0.0.0.0 --port 8000 --workers 1
        head to:
            http://localhost:8000/static/index.html

dataset: https://www.kaggle.com/datasets/muki2003/yolo-drone-detection-dataset

With 💻, ☕ & 💖 ~ Sriram