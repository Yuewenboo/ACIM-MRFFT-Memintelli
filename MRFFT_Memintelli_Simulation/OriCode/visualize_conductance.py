import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# 确保可以导入当前目录的模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from memmat_mod import bitslicedpe
from get_matrix import get_DFT_Matrix

# 初始化memmatint (使用与core_mrfft_testing_int.py相同的参数)
memmatint = bitslicedpe(mode='circuit', HGS=1e-4, LGS=1e-5, g_level=2, var=0.05, vnoise = 0, wire_resistance=0, rdac=2048, radc=1024, vread=0.2, array_size=(32, 32))

def visualize_dft_conductance(N, filename, mblk=[1]*8, slices_layout=(2, 4)):
    """
    可视化RRAM阵列上DFT矩阵的电导映射图
    
    参数:
        N: DFT矩阵大小 (例如 16 或 256)
        filename: 输出文件名
        mblk: 比特切片配置 (默认8个切片)
        slices_layout: 子图布局 (行, 列)
    """
    print(f"正在生成 DFT-{N} 的电导映射图...")
    
    # 1. 生成DFT矩阵 (取实部作为示例)
    # get_DFT_Matrix返回: 实部, 虚部, 复数矩阵
    re_DFT, im_DFT, DFT_matrix = get_DFT_Matrix(N)
    target_matrix = re_DFT
    
    # 2. 量化/切片矩阵
    # 调用 memmatint 的私有方法 __QuantMap 进行比特切片
    # 返回形状: (切片数, 行, 列)
    matint = memmatint._bitslicedpe__QuantMap(target_matrix, blk=mblk)
    
    num_slices = len(mblk)
    
    # 3. 设置绘图
    rows, cols = slices_layout
    fig, axes = plt.subplots(rows, cols, figsize=(cols*3, rows*3))
    
    # 处理只有一个子图的情况
    if rows * cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    # 4. 将每个切片转换为电导值并绘制
    for i in range(min(num_slices, len(axes))):
        slice_idx = i
        # 在 memmat_mod 中，循环通常使用倒序索引: mblk[-1-i]
        # 这里保持一致以获得正确的电导缩放
        current_blk_val = mblk[-1-slice_idx]
        mmax_val = 2**current_blk_val - 1
        
        # 获取当前切片的整数矩阵
        slice_int = matint[slice_idx, :, :]
        
        # 转换为电导 (G)
        G = memmatint.Num2R(slice_int, mmax_val)
        
        # 绘制 (转换为 µS 以便阅读，与论文图一致)
        im = axes[i].imshow(G * 1e6, cmap='viridis') 
        axes[i].set_title(f"Slice {i+1} (Bit value {current_blk_val})")
        axes[i].axis('off')
    
    # 隐藏未使用的子图
    for i in range(num_slices, len(axes)):
        axes[i].axis('off')
        
    # 添加颜色条
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cbar_ax, label='SONOS conductance (µS)')
    
    plt.suptitle(f"DFT-{N} Array Conductance Map ({num_slices} slices)\nTotal Devices: {N}x{N}x{num_slices} = {N*N*num_slices}", fontsize=14)
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    print(f"可视化结果已保存至 {filename}")

if __name__ == "__main__":
    # 1. 可视化 DFT-16 (对应论文图左侧)
    # 16x16 矩阵, 8个切片 -> 2048 个器件
    visualize_dft_conductance(16, "DFT_16_conductance_viz.png", mblk=[1]*8, slices_layout=(2, 4))
    
    # 2. 可视化 DFT-256 (对应论文图右侧)
    # 256x256 矩阵, 8个切片 -> 524,288 个器件
    # 由于图像较大，这里只展示其中一个切片或者全部但缩小显示
    # 下面代码生成所有8个切片的概览
    # visualize_dft_conductance(256, "DFT_256_conductance_viz.png", mblk=[1]*8, slices_layout=(2, 4))
