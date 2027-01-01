import math
import numpy as np
import pandas as pd
from pathlib import Path
from matplotlib import pyplot as plt
from matplotlib.colors import hsv_to_rgb

def expand_image(original_image, new_height, new_width):
    # 获取原图像的尺寸
    a, b = original_image.shape

    # 创建一个新的全零数组，尺寸为 (new_height, new_width)
    new_image = np.zeros((new_height, new_width))

    # 计算放置原图像的位置，使其尽可能居中
    start_x = (new_height - a) // 2
    start_y = (new_width - b) // 2

    # 将原图像放置到新图像的中心
    new_image[start_x:start_x + a, start_y:start_y + b] = original_image

    return new_image

pi = math.pi
phi0 = 2.07e-15

x_num = 200
y_num = 200
z_num = 10
universe_avg = (x_num, y_num, 1)
cellsize = (2e-9, 2e-9, 2e-9)
new_size = (256, 256, 1)

mu0 = 4e-7 * pi  # Permeability
mum = 1e5 * mu0
ms = 100000

ms_lib = [17000, 34000, 85000, 170000, 340000, 850000, 1700000]
K_lib = [-100000, -50000, -20000, -10000, 0, 10000, 20000, 50000, 100000, 200000, 500000, 1000000]
Kvec_lib = [(0, 0, 1), (0, 1, 0), (0 ,1, 1)]
A_lib = [5e-12, 1e-11, 1.5e-11, 2e-11]
DMI_lib = [0, 0.0002, 0.0005, 0.001, 0.002, 0.005]
a, b, c, d, e = 0, 0, 0, 0, 0

for a, ams in enumerate(ms_lib,1):
    for b, bK in enumerate(K_lib,1):
        for c, cKvec in enumerate(Kvec_lib,1):
            for d, dA in enumerate(A_lib,1):
                for e, eDMI in enumerate(DMI_lib,1):
                    abcde = format(a, 'X') + format(b, 'X') + format(c, 'X') + format(d, 'X') + format(e, 'X')
                    # Load m
                    if not Path(f'data/{abcde}1-bulk.out/m000000.ovf').exists():
                        print(f"文件缺失:{abcde}1-bulk.out/m000000.ovf")
                        continue
                    data = pd.read_table(f'data/{abcde}1-bulk.out/m000000.ovf', sep=r'\s+', comment="#", header=None, dtype=np.float64)
                    data = np.array(data).reshape(x_num*y_num*z_num,3)
                    mx = data[:,0]
                    my = data[:,1]
                    mz = data[:,2]
                    mx = np.array(mx).reshape(x_num,y_num,z_num, order='F')
                    my = np.array(my).reshape(x_num,y_num,z_num, order='F')
                    mz = np.array(mz).reshape(x_num,y_num,z_num, order='F')

                    # average over the z-direction
                    mx_avg = expand_image(np.mean(mx, axis=2), new_size[0], new_size[1])
                    my_avg = expand_image(np.mean(my, axis=2), new_size[0], new_size[1])
                    mz_avg = expand_image(np.mean(mz, axis=2), new_size[0], new_size[1])

                    # 计算面内磁化方向（角度）和模长
                    angle = np.arctan2(my_avg, mx_avg)  # 范围 [-π, π]
                    zero_mask = (mx_avg == 0) & (my_avg == 0) & (mz_avg == 0)
                    angle[zero_mask] = 0.0

                    # 归一化角度到 [0, 1] 作为色相 H
                    hue = (angle + np.pi) / (2 * np.pi)

                    # 饱和度 = 1 恒定不变
                    saturation = np.ones_like(hue)

                    # 构建 HSV 图像（|mz| 越大，亮度越低）
                    value = 1.0 - np.abs(mz_avg)
                    value = np.clip(value, 0, 1)
                    hsv_image = np.stack([hue, saturation, value], axis=-1)

                    # 转为 RGB 图像
                    rgb_image = hsv_to_rgb(hsv_image)
                    rgb_image[zero_mask] = [0.0, 0.0, 0.0]
                    plt.imsave(f'Magnetization_image/{abcde}1-bulk-magnetization.jpg', rgb_image)
                    print(abcde)

                    # # 可视化
                    # plt.figure(figsize=(6, 6))
                    # plt.imshow(rgb_image, origin='lower')
                    # plt.axis('off')
                    # plt.show()
