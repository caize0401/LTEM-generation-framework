# PyLorentz 重建

先安装 PyLorentz：

```bat
pip install git+https://github.com/PyLorentz/PyLorentz.git
```

对模拟测试集做 TIE 重建：

```bat
conda activate ltem-sim
python evaluate_pylorentz.py --name pylorentz_tie --phase test
```

对已整理的正焦 / 过焦 / 欠焦图像做重建：

```bat
python reconstruct_domains.py --help
```
