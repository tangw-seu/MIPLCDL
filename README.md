# A PyTorch Implementation of MIPLCDL

This is a PyTorch implementation of our paper "Calibratable Disambiguation Loss for Multi-Instance Partial-Label Learning", accepted by IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI).

```bib
@article{tang2026miplcdl,
  author       = {Wei Tang and Yin-Fang Yang and Weijia Zhang and Min-Ling Zhang},
  title        = {Calibratable Disambiguation Loss for Multi-Instance Partial-Label Learning},
  journal      = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year         = {2026},
}
```



## Requirements

```sh
numpy==1.21.5
scikit_learn==1.3.0
scipy==1.7.3
torch==1.12.0
```

To install the required packages, please run the following command:

```sh
pip install numpy==1.21.5 scikit-learn==1.3.0 scipy==1.7.3 torch==1.12.0
```



## Datasets

Please put the datasets under `./data/`. The expected directory structure is:

```sh
data/
  MNIST_MIPL/
    MNIST_MIPL_r1.mat
    MNIST_MIPL_r2.mat
    MNIST_MIPL_r3.mat
    index/
      index1.mat
      ...
      index10.mat
```

The supported datasets include `MNIST_MIPL`, `FMNIST_MIPL`, `Birdsong_MIPL`, `SIVAL_MIPL`, and `CRC_MIPL`.



## Reproductions

To reproduce the results in the paper, please run the following commands:

```sh
CUDA_VISIBLE_DEVICES=0 python main.py --att DAM --lt CC --ds MNIST_MIPL --ds_suffix 1 --normalize false --lr 0.01 --epochs 100
CUDA_VISIBLE_DEVICES=0 python main.py --att DAM --lt CN --ds MNIST_MIPL --ds_suffix 1 --normalize false --lr 0.01 --epochs 100
CUDA_VISIBLE_DEVICES=0 python main.py --att SAM --lt CC --ds MNIST_MIPL --ds_suffix 1 --normalize false --lr 0.01 --epochs 100
CUDA_VISIBLE_DEVICES=0 python main.py --att SAM --lt CN --ds MNIST_MIPL --ds_suffix 1 --normalize false --lr 0.01 --epochs 100
CUDA_VISIBLE_DEVICES=0 python main.py --att MAM --lt CC --ds MNIST_MIPL --ds_suffix 1 --normalize false --lr 0.01 --epochs 100 --init_tau 5. --min_tau 0.5
CUDA_VISIBLE_DEVICES=0 python main.py --att MAM --lt CN --ds MNIST_MIPL --ds_suffix 1 --normalize false --lr 0.01 --epochs 100 --init_tau 5. --min_tau 0.5
```



This package is only free for academic usage. Have fun!
