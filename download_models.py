"""Download and verify local models. No photographs are sent to the network."""
import hashlib
from pathlib import Path
import urllib.request

MODELS = [
    ("retouch_generator.onnx", "https://github.com/aoguai/LiYing/releases/download/LiYingModel/retouch_generator.onnx", "b09583dc09d9e72d97869ffbe0bdb7d251912271ac4f00e94d2d911410819c1c"),
    ("skin_retouch_mask.onnx", "https://github.com/aoguai/LiYing/releases/download/LiYingModel/skin_retouch_mask.onnx", "d5b2a94201849f24ab4c38f2c56d52b1df6a2e6dd178f0f94e25f21997e5a16a"),
    ("face_detector.onnx", "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    ("hair_face_parser.onnx", "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx", "0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f"),
    ("hair_matte_modnet.onnx", "https://github.com/yakhyo/modnet/releases/download/weights/modnet_photographic.onnx", "5069a5e306b9f5e9f4f2b0360264c9f8ea13b257c7c39943c7cf6a2ec3a102ae"),
    ("hair_inpaint_lama.onnx", "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/inpainting_lama/inpainting_lama_2025jan.onnx", "7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2"),
    ("hair_matte_birefnet_portrait.onnx", "https://huggingface.co/onnx-community/BiRefNet-portrait-ONNX/resolve/96826902cfff63c7a13303f16fcd7327440551c0/onnx/model_fp16.onnx", "4c05930c0b6f1418d02eb1de81c46fe37638ba54f5a93adeb5c674521db10110"),
    ("hair_matte_vitmatte.onnx", "https://huggingface.co/Xenova/vitmatte-small-composition-1k/resolve/5e04250/onnx/model.onnx", "bf28d2e0be2c073286e88d60ad649d7123da2749a2d99133fd1098d5887e0225"),
]


def main():
    folder = Path(__file__).resolve().parent / "models"
    folder.mkdir(exist_ok=True)
    for filename, url, expected in MODELS:
        target = folder / filename
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            print(f"Verified: {filename}", flush=True)
            continue
        download(target, url, expected)
    print("All eight local models are ready.")


def download(target, url, expected):
    partial = target.with_suffix(".download")
    print(f"Downloading {target.name}...", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "PortraitLab-personal-prototype/0.7"})
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != expected:
            raise RuntimeError("Model checksum did not match. Existing model has not been changed.")
        partial.replace(target)
        print("AI model verified and ready.")
    finally:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
