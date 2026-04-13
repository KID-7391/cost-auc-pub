# Cost-aware AUC Optimization via Adaptive Kernel Density Estimation

This is the official code for the paper "**Cost-aware AUC Optimization via Adaptive Kernel Density Estimation**" accepted by **IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)**. 

[![paper](https://img.shields.io/badge/IEEE-Paper-b31b1b.svg?style=flat)](https://ieeexplore.ieee.org/abstract/document/11277400)

**Authors: Peisong Wen, Qianqian Xu, Zhiyong Yang, Huiyang Shao, Linchao Zhang, Qingming Huang**   

## 💻 Environments
* **Ubuntu** 20.04
* **Python** 3.9
* **Pytorch** (version >= 1.9.0 recommended)

## 🔧 Installation

1. Clone this repository

    ```bash
    # git clone https://github.com/KID-7391/cost-auc-pub.git
    cd cost-auc-pub
    ```

2. Create a virtual environment and activate it

    ```bash
    conda create --name cost_auc python=3.9
    conda activate cost_auc
    ```

3. Install the required dependencies (modify according to your specific environment)

    ```bash
    pip install torch torchvision numpy scikit-learn
    ```

## 🚀 Training

### Dataset Preparation

1. We have provided some generated data splits (like `cifar-10-long-tail` and `cifar-100-long-tail` in `.npy` format) under the `data/` directory.
2. For the **Tiny-ImageNet** dataset, you can download the original images and we recommend using the LMDB format for faster I/O.
   * **Tiny-ImageNet Download**: [https://drive.google.com/file/d/1nbtLz3RnSGqspQv81Sp16pJfrbwNoiC-/view?usp=sharing](#)
   * **LMDB Format Data**: [https://drive.google.com/file/d/1k9GWp1BLMfeZrxJm8xG1al6FEXxhnLoK/view?usp=sharing](#)
3. Ensure the datasets are placed correctly according to the configuration files in `configs/datasets/`.

### Scripts

The core training logic is implemented in `train.py`. The overall training workflow is divided into two sequential steps:

**1. HyperParameter Search**
First, search for the optimal hyper-parameters using `train_search.py`. This step traverses through combinations based on your configurations.
```bash
python train_search.py --config configs/search/normal/ours_new_cifar-10.json
```

**2. Repeat Experiments with Multiple Seeds**
After obtaining the optimal hyper-parameters, use `train_repeat_seed.py` to run the main experiments across multiple random seeds for robustness. This script invokes the main training process in `train.py`.
```bash
python train_repeat_seed.py
```

*Note: You can also use the shell workflows provided within the `script/` folder (such as `script/cifar/`, `script/tiny-imagenet/`, and `script/jane-street/`) for batched executions.*

## 🖋️ Citation

If you find this repository useful in your research, please cite our paper:

```bibtex
@article{wen2025costaware,
    title={Cost-aware AUC Optimization via Adaptive Kernel Density Estimation},
    author={Wen, Peisong and Xu, Qianqian and Yang, Zhiyong and Shao, Huiyang and Zhang, Linchao and Huang, Qingming},
    journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
    volume={48},
    number={3},
    pages={3604--3621},
    year={2025},
    url={https://ieeexplore.ieee.org/abstract/document/11277400}
}
```

## 📧 Contact us

If you have any specific questions about the code or paper, please feel free to raise an issue or contact the authors (Email: wenpeisong@ucas.ac.cn).
