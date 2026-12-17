"""Pinned sources for the optional MP4 installer. No third-party assets are bundled."""
from pathlib import Path

VIDEO = Path("local/video")
FRONTEND = VIDEO / "frontend"
HUB = VIDEO / "torch/hub"
DROID = FRONTEND / "thirdparty/DROID-SLAM/thirdparty"
CUDA = VIDEO / "cuda"
TRAM = "https://raw.githubusercontent.com/yufu-wang/tram/4861c112f3c148201326680a50c9199650da6088/"

# Each archive contains a single top-level directory.
SOURCES = {
    "frontend": (FRONTEND, "https://codeload.github.com/bear-ty/BeyondRetarget_plus/tar.gz/79164a502d29d0968cc945921c39d95175047958",
                 "aaf4cf3f72aac2b922babdf966ed1622adaa0e2c4310e7b2b92f355cacad17e1"),
    "eigen": (DROID / "eigen", "https://gitlab.com/libeigen/eigen/-/archive/42aa3d17cd27ecdfa34b81100314749f72c00256/eigen-42aa3d17cd27ecdfa34b81100314749f72c00256.tar.gz",
              "96e78bacf1d75d8accd52cc37dd2a1ce8b38476c471fccc79af00f2701fada1d"),
    "lietorch": (DROID / "lietorch", "https://codeload.github.com/princeton-vl/lietorch/tar.gz/0fa9ce8ffca86d985eca9e189a99690d6f3d4df6",
                 "4d169d6b5ddc7e5c0975749575cf150ddcd646954a27bb0d66bcca6ecec2ab9f"),
    "midas": (HUB / "intel-isl_MiDaS_master", "https://codeload.github.com/isl-org/MiDaS/tar.gz/454597711a62eabcbf7d1e89f3fb9f569051ac9b",
              "9ba43907030b57a0cd21ab9c2029611e8f587c54e8093f0fd6ab5b14016a0ed6"),
}
TOOLKIT = {
    "nvcc": (CUDA, "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.1.105-archive.tar.xz",
             "0b85f7eee17788abbd170b0b493c74ce2e9fd5a9604461b99c2c378165e1083b"),
    "cccl": (CUDA, "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.1.109-archive.tar.xz",
             "b84ef3ec3dc1b4891267be25846f0c3ed7f9fa84154d59eba805402b86991baa"),
}
TRAM_FILES = {
    "thirdparty/camcalib/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "thirdparty/camcalib/model.py": "a54effb560e47a7b372a28d9347f4fc6d09e38c20a7b94b9e1ba86c94b1e1a29",
    "thirdparty/camcalib/cam_utils.py": "8bea8bc4ff8dac129b243280cd45646176d60b0702264adc94664b88c52c752e",
    "thirdparty/camcalib/resnet.py": "07f1a7a42a49558f7573929bbd6d4ddb9b579e94f0bad374f75c55bc53324f2f",
    "data/smpl/J_regressor_extra.npy": "cc968ea4f9855571e82f90203280836b01f13ee42a8e1b89d8d580b801242a89",
    "data/smpl/smpl_mean_params.npz": "6fd6dd687800da946d0a0492383f973b92ec20f166a0b829775882868c35fcdd",
}
MODELS = {
    "data/pretrain/droid.pth": (
        "gdrive:1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh",
        "46476ef64cde45a97504910d6f3de2eef7b398ec1c6e4e668815c29076024526"),
    "data/pretrain/camcalib_sa_biased_l2.ckpt": (
        "https://huggingface.co/Datawhale/spring-festival-wushu-robot-replication-model/resolve/d909cdac42f214206c088c671af9d1ba0d9760d9/data/pretrain/camcalib_sa_biased_l2.ckpt",
        "e4480cdd546ff8322978ef76e93c7a70a7d5e82c1390cbdd7a95473ac4595b48"),
    "data/pretrain/vimo_checkpoint.pth.tar": (
        "https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL/resolve/39a143ab8ff830a593f92b7ddf5d66c99e59bb44/checkpoint/GEM-SMPL/inputs/checkpoints/vimo/vimo_checkpoint.pth.tar",
        "197c333255dced98f48b67c0c2f6c630a5d1fe246fa9131f95aa4f15fb4080e0"),
    "data/pretrain/sam_vit_h_4b8939.pth": (
        "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
        "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e"),
    "assets/yolo/yolov8x.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8x.pt",
        "3df4ada6b4dad6d657868f2fdf7faecfb34dcfccf3a25c4b82079064718524c8"),
}
ZOE = ("https://github.com/isl-org/ZoeDepth/releases/download/v1.0/ZoeD_M12_N.pt",
       "c97f94c4d53c5b788af46c5da0462262aebb37ea116fd70014bcbba93146c33b")
