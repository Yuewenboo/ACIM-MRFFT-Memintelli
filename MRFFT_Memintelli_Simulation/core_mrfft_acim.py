# -*- coding: utf-8 -*-
import math
import os
import random
from PIL import Image
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import multiprocessing
from multiprocessing import Pool, freeze_support
from tqdm import tqdm

from get_matrix import get_DFT_Matrix, get_IDFT_Matrix
from core_image_sum import Get_complex_PSNR, Get_Pic_SSIM
from config_manager import CIM_FFT_Config
from memintelli.pimpy.data_formats import SlicedData

# ================= 全局配置与存内计算引擎初始化 =================
# 基于原 bitslicedpe 参数实例化统一接口配置类
# 原参数: HGS=1e-4, LGS=1e-5, g_level=2, var=0.05, vnoise=0, rdac=2048, radc=1024, array_size=(32, 32)
config = CIM_FFT_Config(
    N=512, radix_a=16, radix_b=32,
    paral_size=(32, 32), quant_gran=(32, 32),
    HRS=1e5,            # LGS = 1e-5 -> HRS = 1e5
    LRS=1e4,            # HGS = 1e-4 -> LRS = 1e4
    g_level=2,
    write_variation=0.05,
    read_variation=0.0,
    vnoise=0.0,
    adc_precision=10,   # 2^10 = 1024
    dac_precision=11,   # 2^11 = 2048
    rate_stuck_on=0.0,
    rate_stuck_off=0.0
)

# 强制使用 CPU 进行多进程模拟以免 CUDA IPC 报错，也可根据需要换为 cuda
device = torch.device("cpu")
mem_engine = config.build_mem_engine(device)

# 获取CPU核心数
CPU_CORES = multiprocessing.cpu_count()
BATCH_SIZE_SMALL = max(1, CPU_CORES // 2)
BATCH_SIZE_LARGE = max(1, CPU_CORES)


# ================= ACIM 核心转换与 MVM 逻辑 =================

def complex_to_acim_matrix(W_complex):
    """
    【数学映射规则】
    将 N x M 的复数权重矩阵，展开成一个 2N x 4M 的纯正实数(电导靶值)映射矩阵。
    由于 RRAM 电导只能为正，实部和虚部均表示为差分对: G+ - G-
    上半部分 (对应 X_re): [W_re_pos, W_re_neg, W_im_pos, W_im_neg]
    下半部分 (对应 X_im): [W_im_neg, W_im_pos, W_re_pos, W_re_neg]
    这样展开后矩阵中没有负数，满足物理限制。
    """
    W_re = np.real(W_complex)
    W_im = np.imag(W_complex)
    
    W_re_pos = np.maximum(W_re, 0)
    W_re_neg = np.maximum(-W_re, 0)
    W_im_pos = np.maximum(W_im, 0)
    W_im_neg = np.maximum(-W_im, 0)
    
    top = np.concatenate([W_re_pos, W_re_neg, W_im_pos, W_im_neg], axis=1)
    bottom = np.concatenate([W_im_neg, W_im_pos, W_re_pos, W_re_neg], axis=1)
    
    W_acim = np.concatenate([top, bottom], axis=0) # shape: (2N, 4M)
    return W_acim

def complex_to_acim_input(X_complex):
    """
    将复数输入向量 (B x N) 拆分组合为实数拼接向量 (B x 2N)
    [X_re, X_im]
    """
    X_re = np.real(X_complex)
    X_im = np.imag(X_complex)
    X_acim = np.concatenate([X_re, X_im], axis=1) # shape: (B, 2N)
    return X_acim

def acim_output_to_complex(O_acim):
    """
    将 MVM 跑出来的结果 (B x 4M) 组合回复数结果 (B x M)
    O_acim = [O1, O2, O3, O4]
    Y_re = O1 - O2
    Y_im = O3 - O4
    """
    M = O_acim.shape[1] // 4
    O1 = O_acim[:, 0:M]
    O2 = O_acim[:, M:2*M]
    O3 = O_acim[:, 2*M:3*M]
    O4 = O_acim[:, 3*M:4*M]
    
    Y_re = O1 - O2
    Y_im = O3 - O4
    return Y_re + 1j * Y_im

def acim_mvm(A_complex, W_complex, xblk, mblk):
    """
    执行纯模拟存内计算矩阵乘法 (ACIM MVM)
    使用 MemIntelli 的 DPETensor 替代原代码的 MapReduceDot
    """
    # 1. 差分映射
    A_acim = complex_to_acim_input(A_complex)
    W_acim = complex_to_acim_matrix(W_complex)
    
    # 2. 转换为 PyTorch Tensor
    A_tensor = torch.tensor(A_acim, dtype=torch.float32, device=device)
    W_tensor = torch.tensor(W_acim, dtype=torch.float32, device=device)
    
    input_slice = torch.tensor(xblk, device=device)
    weight_slice = torch.tensor(mblk, device=device)
    
    # 3. 严格使用 SlicedData 封装
    P_in = config.paral_size[1]
    input_data = SlicedData(input_slice, device=device, bw_e=None, is_weight=False, 
                            paral_size=(1, P_in), quant_gran=(1, P_in))
    weight_data = SlicedData(weight_slice, device=device, bw_e=None, is_weight=True, 
                             paral_size=config.paral_size, quant_gran=config.quant_gran)
                             
    input_data.slice_data_imp(mem_engine, A_tensor)
    weight_data.slice_data_imp(mem_engine, W_tensor)
    
    # 4. DPETensor 计算
    with torch.no_grad():
        result_tensor = mem_engine(input_data, weight_data)
    result_acim = result_tensor.cpu().numpy()
    
    # 5. 组合回复数
    return acim_output_to_complex(result_acim)


# ================= 原有 MRFFT 核心逻辑 (适配 ACIM MVM) =================

def mixed_radix_fft_reorder(A, N, a, b):
    assert N == a * b, "N must be equal to a * b"
    reordered_data = np.zeros(N, dtype=complex)
    for n in range(N):
        n1 = n // a
        n0 = n % a
        reordered_data[n] = A[n0 * b + n1]
    return reordered_data

def mixed_radix_ifft_reorder(A, N, a, b):
    assert N == a * b, "N must be equal to a * b"
    reordered_data = np.zeros(N, dtype=complex)
    for n in range(N):
        n1 = n // a
        n0 = n % a
        reordered_data[n] = A[n1 + n0 * b]
    return reordered_data

def generate_matrices(a, b):
    re_DFT_a, im_DFT_a, DFT_a = get_DFT_Matrix(a)
    DFT_a = np.where(np.abs(DFT_a.real) < 1e-8, 0, DFT_a.real) + 1j * np.where(np.abs(DFT_a.imag) < 1e-8, 0, DFT_a.imag)

    re_DFT_large, im_DFT_large, DFT_large = get_DFT_Matrix(a * b)
    extracted_columns = DFT_large[:, :b]
    extracted_columns = np.where(np.abs(extracted_columns.real) < 1e-8, 0, extracted_columns.real) + 1j * np.where(np.abs(extracted_columns.imag) < 1e-8, 0, extracted_columns.imag)

    y_matrices = []
    for i in range(a):
        rows = np.arange(i, a*b, a)
        extracted_rows = extracted_columns[rows, :]
        extracted_rows = np.where(np.abs(extracted_rows.real) < 1e-8, 0, extracted_rows.real) + 1j * np.where(np.abs(extracted_rows.imag) < 1e-8, 0, extracted_rows.imag)
        y_matrices.append(extracted_rows.T)
    
    return DFT_a, y_matrices

def generate_inverse_matrices(a, b):
    re_IDFT_a, im_IDFT_a, IDFT_a = get_IDFT_Matrix(a)
    IDFT_a = np.where(np.abs(IDFT_a.real) < 1e-8, 0, IDFT_a.real) + 1j * np.where(np.abs(IDFT_a.imag) < 1e-8, 0, IDFT_a.imag)

    re_IDFT_large, im_IDFT_large, IDFT_large = get_IDFT_Matrix(a * b)
    extracted_columns = IDFT_large[:, :b]
    extracted_columns = np.where(np.abs(extracted_columns.real) < 1e-8, 0, extracted_columns.real) + 1j * np.where(np.abs(extracted_columns.imag) < 1e-8, 0, extracted_columns.imag)

    y_matrices = []
    for i in range(a):
        rows = np.arange(i, a*b, a)
        extracted_rows = extracted_columns[rows, :]
        extracted_rows = np.where(np.abs(extracted_rows.real) < 1e-8, 0, extracted_rows.real) + 1j * np.where(np.abs(extracted_rows.imag) < 1e-8, 0, extracted_rows.imag)
        y_matrices.append(extracted_rows.T)
    
    return IDFT_a, y_matrices

def row_multiply_matrices_pim(A, y_matrices, xblk, mblk):
    """
    用 PIM ACIM_MVM 替换原有按行执行的 MapReduceDot
    """
    a, b = A.shape
    result = np.zeros_like(A, dtype=complex)
    
    batch_size = BATCH_SIZE_SMALL
    for i in range(0, a, batch_size):
        end_idx = min(i + batch_size, a)
        batch_size_actual = end_idx - i
        
        for j in range(batch_size_actual):
            idx = i + j
            row_A = A[idx:idx+1, :] # (1, b)
            # ACIM MVM 一次性完成复数乘加
            res = acim_mvm(row_A, y_matrices[idx], xblk, mblk)
            result[idx, :] = res[0, :]
            
    return result

def mrifft_pim(N, a, b, A, IDFT_a, y_matrices, xblk, mblk, ablk):
    """
    基于 ACIM 的 IFFT 分解
    """
    assert N == a * b, "N must be equal to a * b"
    A = mixed_radix_ifft_reorder(A, N, a, b)
    A = np.reshape(A, (b, a))
    
    B = np.zeros_like(A, dtype=complex)
    batch_size = BATCH_SIZE_SMALL
    
    for i in range(0, b, batch_size):
        end_idx = min(i + batch_size, b)
        A_batch = A[i:end_idx, :]
        B[i:end_idx, :] = acim_mvm(A_batch, IDFT_a, xblk, mblk)
        
    result = row_multiply_matrices_pim(B.T, y_matrices, ablk, mblk).flatten(order='F')
    return result / N

# ================= 多进程调度 =================

def process_row_i(args):
    i, N, a, b, data, DFT_a, y_matrices, xblk, mblk, ablk = args
    result_buf = mrifft_pim(N, a, b, data, DFT_a, y_matrices, xblk, mblk, ablk)
    return result_buf

def mrifft_2d_pim_parallel(N, a, b, INPUT_matrix, IDFT_a, y_matrices, xblk, mblk, ablk):
    result_row = np.zeros(INPUT_matrix.shape, dtype=complex)
    result = np.zeros(INPUT_matrix.shape, dtype=complex)
    
    with Pool(processes=CPU_CORES) as pool:
        total_rows = len(INPUT_matrix)
        all_args_rows = [(j, N, a, b, INPUT_matrix[j,:], IDFT_a, y_matrices, xblk, mblk, ablk) 
                        for j in range(total_rows)]
        
        for i, result_buf in enumerate(tqdm(
            pool.imap(process_row_i, all_args_rows), total=total_rows, desc="处理行"
        )):
            result_row[i,:] = result_buf
            
        total_cols = len(INPUT_matrix[0])
        all_args_cols = [(j, N, a, b, result_row[:,j], IDFT_a, y_matrices, xblk, mblk, ablk) 
                        for j in range(total_cols)]
        
        for i, result_buf in enumerate(tqdm(
            pool.imap(process_row_i, all_args_cols), total=total_cols, desc="处理列"
        )):
            result[:,i] = result_buf
            
    return result

# ================= 主入口 =================

if __name__ == '__main__':
    freeze_support()
    multiprocessing.set_start_method('spawn', force=True) # 增加 spawn 以保障引擎在多进程下不崩
    
    input_folder = 'liver_slices'
    
    # 避免没文件夹时报错，测试时可以先创建
    if not os.path.exists(input_folder):
        os.makedirs(input_folder)
        print(f"请在 {input_folder} 文件夹中放入 png 图片进行测试。")
    
    results_df = pd.DataFrame(columns=['Image_Name', 'PSNR', 'SSIM'])
    image_files = [f for f in os.listdir(input_folder) if f.endswith('.png')]
    image_files.sort()
    
    # 使用 config 中定义好的参数
    N = config.N
    a = config.radix_a
    b = config.radix_b
    
    IDFT_a, y_matrices_i = generate_inverse_matrices(a, b)
    
    for image_file in image_files:
        print(f"Processing {image_file}...")
        
        image_path = os.path.join(input_folder, image_file)
        image = Image.open(image_path).convert('L')
        image_matrix = np.array(image)
        image_matrix = image_matrix[:N, :N]
        
        # FFT 
        transformed_matrix_numpy = np.fft.fft2(image_matrix)
        
        # PIM IFFT
        reconstructed_matrix_pim = mrifft_2d_pim_parallel(
            N, a, b, transformed_matrix_numpy, 
            IDFT_a, y_matrices_i, 
            xblk=[1 for _ in range(12)], 
            mblk=[1 for _ in range(8)],
            ablk=[1 for _ in range(12)]
        )
        
        psnr = Get_complex_PSNR(image_matrix, reconstructed_matrix_pim)
        ssim = Get_Pic_SSIM(image_matrix, reconstructed_matrix_pim)
        
        results_df = pd.concat([results_df, pd.DataFrame({
            'Image_Name': [image_file], 'PSNR': [psnr], 'SSIM': [ssim]
        })], ignore_index=True)
        
        plt.imsave(
            f"acim_{image_file}", 
            np.real(reconstructed_matrix_pim),
            cmap='gray', vmin=0, vmax=255
        )
        
        print(f"Completed {image_file}: PSNR = {psnr:.2f}, SSIM = {ssim:.4f}")
    
    if len(image_files) > 0:
        results_df.to_csv('acim_fft_reconstruction_metrics.csv', index=False)
        print("\nAll processing completed. Results saved to acim_fft_reconstruction_metrics.csv")
        print("\nSummary Statistics:")
        print(f"Average PSNR: {results_df['PSNR'].mean():.2f}")
        print(f"Average SSIM: {results_df['SSIM'].mean():.4f}")
