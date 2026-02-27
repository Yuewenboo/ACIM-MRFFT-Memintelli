import math
import os
import random
from PIL import Image
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from get_matrix import get_DFT_Matrix 
from get_matrix import get_IDFT_Matrix
from memmat_mod import bitslicedpe
from memmatfp_mod import fpmemdpe
from core_image_sum import Get_complex_PSNR
from core_image_sum import Get_Pic_SSIM
from tqdm import tqdm
import multiprocessing
from multiprocessing import Pool, freeze_support
import scipy.ndimage
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim



# memmatint = bitslicedpe(mode='circuit', HGS=1e-4, LGS=1e-5, g_level=2, var=0.03, vnoise = 0, wire_resistance=0, rdac=2048, radc=1024, vread=0.2, array_size=(128, 128), N=128, D=2000, M=9000, Q=18000)
memmatint = bitslicedpe(mode='csv', HGS=1e-4, LGS=1e-5, g_level=2, var=0.03, vnoise = 0, wire_resistance=0, rdac=2048, radc=1024, vread=0.2, array_size=(32, 32), N=32, D=2000, M=9000, Q=18000, csv_output_scaler=1.01)
memmatfp = fpmemdpe(mode='csv', HGS=1e-4, LGS=1e-5, g_level=2, var=0.05, vnoise = 0, wire_resistance=0, rdac=2048, radc=1024, vread=0.2, array_size=(32, 32), N=32, D=2000, M=9000, Q=18000)

# 获取CPU核心数
CPU_CORES = multiprocessing.cpu_count()
BATCH_SIZE_SMALL = CPU_CORES // 2  # 用于单核密集型任务
BATCH_SIZE_LARGE = CPU_CORES      # 用于并行任务

###################MRFFT过程#####################
#输入信息重排序
def mixed_radix_fft_reorder(A, N, a, b):
    """
    Reorder the input sequence indices for Mixed-Radix FFT.
    Parameters:
    N : int - Length of input sequence (should be a * b)
    b : int - First radix
    a : int - Second radix
    """
    # Ensure N is a product of a and b
    assert N == a * b, "N must be equal to a * b"
    # Initialize the input indices
    indices = np.arange(N)
    # Compute the reordered indices
    reordered_data = np.zeros(N, dtype=complex)

    for n in range(N):
        n1 = n // a  # Index corresponding to radix a
        n0 = n % a   # Index corresponding to radix b
        idx = n1 + n0 * b  # Reordered index
        reordered_data[n] = A[idx]

    return reordered_data

#生成第一级 a × a 的 DFT 矩阵和第二级a个 b × b 的矩阵
def generate_matrices(a, b):
    """
    生成第一级 a × a 的 DFT 矩阵和第二级a个 b × b 的矩阵
    """
    # 生成 a×a 的 DFT 矩阵
    re_DFT_a, im_DFT_a, DFT_a = get_DFT_Matrix(a)
    # 将小于1e-8的数变为0(实部虚部分别运算)
    DFT_a =  np.where(np.abs(DFT_a.real) < 1e-8, 0, DFT_a.real) + 1j * np.where(np.abs(DFT_a.imag) < 1e-8, 0, DFT_a.imag)

    # 生成 (ab)×(ab) 的 DFT 矩阵
    re_DFT_large, im_DFT_large, DFT_large = get_DFT_Matrix(a * b)
    
    # 提取前y列
    extracted_columns = DFT_large[:, :b]
    # 将小于1e-8的数变为0
    extracted_columns = np.where(np.abs(extracted_columns.real) < 1e-8, 0, extracted_columns.real) + 1j * np.where(np.abs(extracted_columns.imag) < 1e-8, 0, extracted_columns.imag)

    # 初始化一个列表来存储a个b × b 的矩阵
    y_matrices = []

    # 遍历a个不同的行组
    for i in range(a):
        # 提取第i, i+a, i+2a, ... 行
        # 注意：Python索引是从0开始的，所以第0行实际上是索引0
        rows = np.arange(i, a*b, a)  # 生成从i开始，每隔a的行索引
        extracted_rows = extracted_columns[rows, :]
        # 将小于1e-8的数变为0
        extracted_rows = np.where(np.abs(extracted_rows.real) < 1e-8, 0, extracted_rows.real) + 1j * np.where(np.abs(extracted_rows.imag) < 1e-8, 0, extracted_rows.imag)
        y_matrices.append(extracted_rows.T)
    
    return DFT_a, y_matrices

#将矩阵 A (a 行 b 列的矩阵)的每一行与列表 y_matrices (包含 a 个 b×b 矩阵的列表)中相应的矩阵相乘
def row_multiply_matrices(A, y_matrices):
    """
    将矩阵 A (a 行 b 列的矩阵)的每一行与列表 y_matrices (包含 a 个 b×b 矩阵的列表)中相应的矩阵相乘
    :param A: 
    :param y_matrices: 
    :return: 新的矩阵，存储相乘结果
    """
    # 获取矩阵 A 的行数和列数
    a, b = A.shape
    
    # 创建一个用于存储结果的矩阵
    result = np.zeros_like(A)
    
    # 对于 A 的每一行 i，与 y_matrices 中第 i 个矩阵相乘
    for i in range(a):
        result[i, :] = np.dot(A[i, :], y_matrices[i])
    
    return result

#PIM版本第二级矩阵乘
def row_multiply_matrices_pim(A, y_matrices, xblk=[1 for i in range(10)], mblk=[1 for i in range(10)], bw_e=5):
    """
    将矩阵 A (a 行 b 列的矩阵)的每一行与列表 y_matrices (包含 a 个 b×b 矩阵的列表)中相应的矩阵相乘
    """
    a, b = A.shape
    result = np.zeros_like(A,dtype=complex)
    
    # 使用优化后的批处理大小
    batch_size = BATCH_SIZE_SMALL
    
    # 预分配内存
    re_A = np.real(A)
    im_A = np.imag(A)
    re_y_matrices = np.real(y_matrices)
    im_y_matrices = np.imag(y_matrices)
    
    # 批量处理
    for i in range(0, a, batch_size):
        end_idx = min(i + batch_size, a)
        batch_size_actual = end_idx - i
        
        # 预分配当前批次的结果
        re_result = np.zeros((batch_size_actual, b))
        im_result = np.zeros((batch_size_actual, b))
        
        # 处理当前批次
        for j in range(batch_size_actual):
            idx = i + j
            re_result[j, :] = memmatint.MapReduceDot(re_A[idx, :], re_y_matrices[idx], xblk, mblk) - \
                             memmatint.MapReduceDot(im_A[idx, :], im_y_matrices[idx], xblk, mblk)
            im_result[j, :] = memmatint.MapReduceDot(re_A[idx, :], im_y_matrices[idx], xblk, mblk) + \
                             memmatint.MapReduceDot(im_A[idx, :], re_y_matrices[idx], xblk, mblk)
        
        # 更新结果
        result[i:end_idx, :] = np.where(np.abs(re_result) < 1e-8, 0, re_result) + \
                              1j * np.where(np.abs(im_result) < 1e-8, 0, im_result)
    
    return result

#MRFFT算法主体
def mrfft(N, a, b, A, DFT_a, y_matrices):
    """
    Mixed-Radix FFT algorithm
    Parameters:
    N : int - Length of input sequence (should be a * b)
    b : int - First radix
    a : int - Second radix
    A : array - Input sequence
    """
    # Ensure N is a product of a and b
    assert N == a * b, "N must be equal to a * b"
    A = mixed_radix_fft_reorder(A, N, a, b)
    A = np.reshape(A, (b, a))
    B = np.dot(A, DFT_a)
    result = row_multiply_matrices(B.T, y_matrices).flatten(order='F')
    result = np.where(np.abs(result.real) < 1e-8, 0, result.real) + 1j * np.where(np.abs(result.imag) < 1e-8, 0, result.imag)

    return result

#PIM版本MRFFT算法主体
def mrfft_pim(N, a, b, A, DFT_a, y_matrices, xblk=[1 for i in range(10)], mblk=[1 for i in range(10)], ablk = [1 for i in range(12)], bw_e=5):
    """
    Mixed-Radix FFT algorithm
    Parameters:
    N : int - Length of input sequence (should be a * b)
    b : int - First radix
    a : int - Second radix
    A : array - Input sequence
    """
    assert N == a * b, "N must be equal to a * b"
    A = mixed_radix_fft_reorder(A, N, a, b)
    A = np.reshape(A, (b, a))
    A_re = np.real(A)
    A_im = np.imag(A)
    DFT_a_re = np.real(DFT_a)
    DFT_a_im = np.imag(DFT_a)
    # 直接整体矩阵运算
    B_re_result = memmatint.MapReduceDot(A_re, DFT_a_re, xblk, mblk) - memmatint.MapReduceDot(A_im, DFT_a_im, xblk, mblk)
    B_im_result = memmatint.MapReduceDot(A_re, DFT_a_im, xblk, mblk) + memmatint.MapReduceDot(A_im, DFT_a_re, xblk, mblk)
    B = np.where(np.abs(B_re_result) < 1e-8, 0, B_re_result) + 1j * np.where(np.abs(B_im_result) < 1e-8, 0, B_im_result)
    result = row_multiply_matrices_pim(B.T, y_matrices, ablk, mblk, bw_e).flatten(order='F')
    return result

###################IFFT过程#####################
# 逆变换重排序
def mixed_radix_ifft_reorder(A, N, a, b):
    """
    IFFT的重排序应该与FFT的重排序完全对称
    """
    assert N == a * b, "N must be equal to a * b"
    reordered_data = np.zeros(N, dtype=complex)
    
    for n in range(N):
        n1 = n // a  # 保持与FFT相同的除数
        n0 = n % a   # 保持与FFT相同的除数
        idx = n1 + n0 * b  # 与FFT的重排序公式对称
        reordered_data[n] = A[idx]

    return reordered_data

# 生成逆变换矩阵（不含系数1/N）
def generate_inverse_matrices(a, b):
    """
    生成逆变换所需的矩阵
    """
    # 生成 a×a 的逆DFT矩阵
    re_IDFT_a, im_IDFT_a, IDFT_a = get_IDFT_Matrix(a)

    # 将小于1e-8的数变为0
    IDFT_a = np.where(np.abs(IDFT_a.real) < 1e-8, 0, IDFT_a.real) + 1j * np.where(np.abs(IDFT_a.imag) < 1e-8, 0, IDFT_a.imag)

    # 生成 (ab)×(ab) 的逆DFT矩阵
    re_IDFT_large, im_IDFT_large, IDFT_large = get_IDFT_Matrix(a * b)
    
    # 提取前y列
    extracted_columns = IDFT_large[:, :b]
    # 将小于1e-8的数变为0
    extracted_columns = np.where(np.abs(extracted_columns.real) < 1e-8, 0, extracted_columns.real) + 1j * np.where(np.abs(extracted_columns.imag) < 1e-8, 0, extracted_columns.imag)

    # 初始化存储a个b × b的矩阵的列表
    y_matrices = []

    # 遍历a个不同的行组
    for i in range(a):
        rows = np.arange(i, a*b, a)
        extracted_rows = extracted_columns[rows, :]
        # 将小于1e-8的数变为0
        extracted_rows = np.where(np.abs(extracted_rows.real) < 1e-8, 0, extracted_rows.real) + 1j * np.where(np.abs(extracted_rows.imag) < 1e-8, 0, extracted_rows.imag)
        y_matrices.append(extracted_rows.T)
    
    return IDFT_a, y_matrices

# mrifft逆变换
def mrifft(N, a, b, A, IDFT_a, y_matrices):
    """
    Mixed-Radix Inverse FFT algorithm
    Parameters:
    N : int - Length of input sequence (should be a * b)
    b : int - First radix
    a : int - Second radix
    A : array - Input sequence
    """
    # 确保N是a和b的乘积
    assert N == a * b, "N must be equal to a * b"  
    # 重排序输入序列
    A = mixed_radix_ifft_reorder(A, N, a, b)
    # 重塑为b×a矩阵
    A = np.reshape(A, (b, a))
    # 第一步变换
    B = np.dot(A, IDFT_a)
    # 第二步变换
    result = row_multiply_matrices(B.T, y_matrices).flatten(order='F')
    result = np.where(np.abs(result.real) < 1e-8, 0, result.real) + 1j * np.where(np.abs(result.imag) < 1e-8, 0, result.imag)
    # 添加缩放因子，归一化处理
    result = result / N 

    return result

def mrifft_pim(N, a, b, A, IDFT_a, y_matrices,xblk=[1 for i in range(8)], mblk=[1 for i in range(8)], ablk = [1 for i in range(12)], bw_e=5):
    # Ensure N is a product of a and b
    assert N == a * b, "N must be equal to a * b"
    A = mixed_radix_ifft_reorder(A, N, a, b)
    A = np.reshape(A, (b, a))
    A_re = np.real(A)
    A_im = np.imag(A)
    # 创建一个用于存储结果的矩阵
    B = np.zeros_like(A,dtype=complex)
    B_re_result = np.zeros_like(A)
    B_im_result = np.zeros_like(A)
    IDFT_a_re = np.real(IDFT_a)
    IDFT_a_im = np.imag(IDFT_a)
    B_re_result = memmatint.MapReduceDot(A_re, IDFT_a_re, xblk, mblk)-memmatint.MapReduceDot(A_im, IDFT_a_im, xblk, mblk)
    B_im_result = memmatint.MapReduceDot(A_re, IDFT_a_im, xblk, mblk)+memmatint.MapReduceDot(A_im, IDFT_a_re, xblk, mblk)
    B = np.where(np.abs(B_re_result) < 1e-8, 0, B_re_result) + 1j * np.where(np.abs(B_im_result) < 1e-8, 0, B_im_result)
    result = row_multiply_matrices_pim(B.T, y_matrices,ablk, mblk, bw_e).flatten(order='F')
    # 添加缩放因子，归一化处理
    result = result / N 

    return result

###################二维MRFFT过程#####################
# 2维变换，注意实虚
def mrfft_2d(N, a, b, M, c, d, INPUT_matrix):
    """
    二维混合基数FFT
    Parameters:
    N : int - 矩阵维度（N×N的方阵）
    a, b : int - 混合基数参数，N = a * b
    INPUT_matrix : 2D array - 输入矩阵
    """
    result_row = np.zeros(INPUT_matrix.shape) + 1j* np.zeros(INPUT_matrix.shape)
    for i in range(len(INPUT_matrix)):
        result_buf = mrfft(N,a,b,INPUT_matrix[i,:])
        result_row[i,:] = result_buf
    #再列变换 注意转置
    result = np.zeros(INPUT_matrix.shape) + 1j* np.zeros(INPUT_matrix.shape)
    for i in range(len(INPUT_matrix[0])):
        result_buf_re = mrfft(M,c,d,np.real(result_row[:,i]))#转置了一下
        result_buf_im = mrfft(M,c,d,np.imag(result_row[:,i]))
        result[:,i] = result_buf_re + result_buf_im*1j
        
    return result

def mrifft_2d(N, a, b, INPUT_matrix,IDFT_a, y_matrices):
    """
    二维混合基数IFFT
    Parameters:
    N : int - 矩阵维度（N×N的方阵）
    a, b : int - 混合基数参数，N = a * b
    INPUT_matrix : 2D array - 输入矩阵
    """
    # 先进行行变换
    result_row = np.zeros(INPUT_matrix.shape, dtype=complex)
    for i in range(len(INPUT_matrix)):
        result_row[i,:] = mrifft(N, a, b, INPUT_matrix[i,:],IDFT_a, y_matrices)
    
    # 再进行列变换
    result = np.zeros(INPUT_matrix.shape, dtype=complex)
    for i in range(len(INPUT_matrix[0])):
        result[:,i] = mrifft(N, a, b, result_row[:,i],IDFT_a, y_matrices)
        
    return result

# 新增：并行二维正变换（PIM实现）
def mrfft_2d_pim_parallel(N, a, b, INPUT_matrix, DFT_a, y_matrices, xblk=[1 for i in range(10)], mblk=[1 for i in range(10)], ablk=[1 for i in range(10)], bw_e=5):
    """
    使用PIM实现的并行二维混合基数FFT（正变换）
    """
    result_row = np.zeros(INPUT_matrix.shape, dtype=complex)
    result = np.zeros(INPUT_matrix.shape, dtype=complex)
    with Pool(processes=CPU_CORES) as pool:
        # 处理行
        batch_size = BATCH_SIZE_LARGE
        total_rows = len(INPUT_matrix)
        all_args_rows = [(j, N, a, b, INPUT_matrix[j, :], DFT_a, y_matrices, xblk, mblk, ablk, bw_e)
                        for j in range(total_rows)]
        for i, result_buf in enumerate(tqdm(
                pool.imap(process_row_fft_i, all_args_rows),
            total=total_rows,
                desc="正变换-处理行",
            unit="行"
        )):
            result_row[i, :] = result_buf
        # 处理列
        total_cols = len(INPUT_matrix[0])
        all_args_cols = [(j, N, a, b, result_row[:, j], DFT_a, y_matrices, xblk, mblk, ablk, bw_e)
                        for j in range(total_cols)]
        for i, result_buf in enumerate(tqdm(
                pool.imap(process_row_fft_i, all_args_cols),
            total=total_cols,
                desc="正变换-处理列",
            unit="列"
        )):
            result[:, i] = result_buf
    return result

# 新增：正变换的单行处理函数
def process_row_fft_i(args):
    i, N, a, b, data, DFT_a, y_matrices, xblk, mblk, ablk, bw_e = args
    result_buf = mrfft_pim(N, a, b, data, DFT_a, y_matrices, xblk, mblk, ablk, bw_e)
    return result_buf

def calculate_and_store_metrics(original_img, processed_img, image_file, output_filename, operation_desc, results_list):
    """Calculates PSNR and SSIM, prints them, and stores them in a list."""
    # Ensure processed image is real, clipped, and has the same type as original
    processed_img_real = np.clip(np.real(processed_img), 0, 255).astype(np.uint8)
    
    # Calculate metrics
    psnr_val = psnr(original_img, processed_img_real, data_range=255)
    ssim_val = ssim(original_img, processed_img_real, data_range=255)
    
    # Print to console
    print(f"  - Metric for {output_filename}: PSNR={psnr_val:.2f} dB, SSIM={ssim_val:.4f}")
    
    # Store in list
    results_list.append({
        'Image_File': image_file,
        'Output_File': output_filename,
        'Operation': operation_desc,
        'PSNR': psnr_val,
        'SSIM': ssim_val
    })

#并行化   
if __name__ == '__main__':
    freeze_support()
    
    # 定义输入文件夹路径
    # input_folder = 'input'
    input_folder = 'liver_slices'
    
    # 创建一个列表来存储所有结果
    all_results = []
    
    # 获取文件夹中所有PNG图片
    image_files = [f for f in os.listdir(input_folder) if f.endswith('.png')]
    image_files.sort()  # 按文件名排序
    
    # 设置FFT参数
    # N = 8192
    # a = 128
    # b = 64
    N = 512
    a = 16
    b = 32


    
    # 生成变换矩阵
    DFT_a, y_matrices = generate_matrices(a, b)
    IDFT_a, y_matrices_i = generate_inverse_matrices(a, b)
    
    # 处理每张图片
    for image_file in image_files:
        print(f"Processing {image_file}...")
        
        # 读取图片
        image_path = os.path.join(input_folder, image_file)
        image = Image.open(image_path).convert('L')
        image_matrix = np.array(image)
        # 保存原始灰度图像到output文件夹
        plt.imsave(
            os.path.join('output', image_file.replace('.png', '_gray.png')),
            image_matrix,
            cmap='gray',
            vmin=0,
            vmax=255
        )
        image_matrix = image_matrix[:N, :N]  # 确保尺寸符合要求
        
        # 先进行PIM并行MRFFT正变换
        transformed_matrix_pim = mrfft_2d_pim_parallel(
            N, a, b, image_matrix, 
            DFT_a, y_matrices, 
            xblk=[1 for i in range(12)], 
            mblk=[1 for i in range(8)],
            ablk=[1 for i in range(12)],
            bw_e=7
        )

        # === 3. 方向掩膜、低比特量化直接对原图 ===
        freq_shifted = np.fft.fftshift(transformed_matrix_pim)
        def directional_mask(shape, angle_deg=45, width=20):
            m, n = shape
            y, x = np.ogrid[:m, :n]
            cy, cx = m // 2, n // 2
            angle = np.arctan2(y - cy, x - cx) * 180 / np.pi
            mask = np.abs(angle - angle_deg) < width
            return 1 - mask.astype(float)
        for angle_deg in [0, 45, 90]:
            for width in [10, 30]:
                mask = directional_mask(freq_shifted.shape, angle_deg=angle_deg, width=width)
                masked_freq = freq_shifted * mask
                masked_freq = np.fft.ifftshift(masked_freq)
                masked_img = np.fft.ifft2(masked_freq)
                output_filename = image_file.replace('.png', f'_directional_mask_{angle_deg}_{width}.png')
                plt.imsave(os.path.join('output', output_filename), np.real(masked_img), cmap='gray', vmin=0, vmax=255)
                calculate_and_store_metrics(image_matrix, masked_img, image_file, output_filename, f'Directional Mask (angle={angle_deg})', all_results)
        for step in [4, 8, 16, 32]:
            freq_quant = np.round(np.real(transformed_matrix_pim) / step) * step + 1j * np.round(np.imag(transformed_matrix_pim) / step) * step
            quant_img = np.fft.ifft2(freq_quant)
            output_filename = image_file.replace('.png', f'_freq_bitquant_step{step}.png')
            plt.imsave(os.path.join('output', output_filename), np.real(quant_img), cmap='gray', vmin=0, vmax=255)
            calculate_and_store_metrics(image_matrix, quant_img, image_file, output_filename, f'Freq Quant (step={step})', all_results)

        # === 4. 频域压缩演示 (Thresholding) ===
        freq_shifted_compress = np.fft.fftshift(transformed_matrix_pim)
        magnitudes = np.abs(freq_shifted_compress)
        
        # 遍历不同的压缩率（保留的系数百分比）
        for keep_ratio in [0.1, 0.05, 0.02]: # 保留10%, 5%, 2%
            # 确定阈值
            threshold = np.percentile(magnitudes, (1 - keep_ratio) * 100)
            
            # 应用阈值，保留高幅度系数
            compressed_freq = freq_shifted_compress * (magnitudes >= threshold)
            
            # 逆移位并进行逆FFT
            compressed_freq_ifft = np.fft.ifftshift(compressed_freq)
            compressed_img = np.fft.ifft2(compressed_freq_ifft)
            
            # 保存压缩后的图像
            output_filename = image_file.replace('.png', f'_freq_compress_ratio_{keep_ratio}.png')
            plt.imsave(
                os.path.join('output', output_filename),
                np.real(compressed_img), cmap='gray', vmin=0, vmax=255)
            calculate_and_store_metrics(image_matrix, compressed_img, image_file, output_filename, f'Freq Compress (keep={keep_ratio})', all_results)    

#         # === 预处理函数 ===
#         def add_gaussian_noise(image, mean=0, std=None):
#             # 根据图像尺寸动态调整噪声强度
#             if std is None:
#                 # 对于大尺寸图像，增加噪声强度
#                 if image.shape[0] >= 2048:
#                     std = 30  # 大图像使用更强的噪声
#                 elif image.shape[0] >= 1024:
#                     std = 20  # 中等图像
#                 else:
#                     std = 15  # 小图像
#             noisy = image + np.random.normal(mean, std, image.shape)
#             return np.clip(noisy, 0, 255).astype(np.uint8)
#         
#         def add_blur(image, sigma=None):
#             # 根据图像尺寸动态调整模糊强度
#             if sigma is None:
#                 # 对于大尺寸图像，增加模糊强度
#                 if image.shape[0] >= 2048:
#                     sigma = 8  # 大图像使用更强的模糊
#                 elif image.shape[0] >= 1024:
#                     sigma = 4  # 中等图像
#                 else:
#                     sigma = 2  # 小图像
#             return scipy.ndimage.gaussian_filter(image, sigma=sigma)
#         
#         def add_low_contrast(image, factor=None):
#             # 根据图像尺寸动态调整对比度
#             if factor is None:
#                 # 对于大尺寸图像，使用更低的对比度因子
#                 if image.shape[0] >= 2048:
#                     factor = 0.3  # 大图像使用更低的对比度
#                 elif image.shape[0] >= 1024:
#                     factor = 0.4  # 中等图像
#                 else:
#                     factor = 0.5  # 小图像
#             mean = np.mean(image)
#             return np.clip((image - mean) * factor + mean, 0, 255).astype(np.uint8)
# 
#         # === 1. 频域降噪与增强演示 ===
#         # 1. 高斯噪声 + 频域低通滤波 + 带通滤波
#         noisy_gauss = add_gaussian_noise(image_matrix, mean=0, std=None)
#         plt.imsave(os.path.join('output', image_file.replace('.png', f'_noisy_gauss.png')), noisy_gauss, cmap='gray', vmin=0, vmax=255)
#         # 频域正变换
#         noisy_gauss_fft = mrfft_2d_pim_parallel(
#             N, a, b, noisy_gauss,
#             DFT_a, y_matrices,
#             xblk=[1 for i in range(12)],
#             mblk=[1 for i in range(8)],
#             ablk=[1 for i in range(12)],
#             bw_e=7
#         )
#         def gaussian_lowpass_filter(shape, sigma):
#             m, n = shape
#             y, x = np.ogrid[:m, :n]
#             cy, cx = m // 2, n // 2
#             h = np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * sigma * sigma))
#             return h / h.max()
#         
#         # 根据图像尺寸动态调整低通滤波参数
#         if N >= 2048:
#             lowpass_sigmas = [N//16, N//12]  # 大图像使用更大的sigma
#         elif N >= 1024:
#             lowpass_sigmas = [N//12, N//8]   # 中等图像
#         else:
#             lowpass_sigmas = [N//8, N//12]   # 小图像
#         
#         for sigma_lp in lowpass_sigmas:
#             freq_shifted = np.fft.fftshift(noisy_gauss_fft)
#             glp = gaussian_lowpass_filter(freq_shifted.shape, sigma_lp)
#             smooth_freq = freq_shifted * glp
#             smooth_freq = np.fft.ifftshift(smooth_freq)
#             smooth_img = np.fft.ifft2(smooth_freq)
#             output_filename = image_file.replace('.png', f'_noisy_gauss_smooth_sigma{sigma_lp}.png')
#             plt.imsave(os.path.join('output', output_filename), np.real(smooth_img), cmap='gray', vmin=0, vmax=255)
#             calculate_and_store_metrics(image_matrix, smooth_img, image_file, output_filename, f'Gaussian Denoise (LPF sigma={sigma_lp})', all_results)
#         
#         # === 带通滤波演示 ===
#         def bandpass_filter(shape, low_radius, high_radius):
#             m, n = shape
#             y, x = np.ogrid[:m, :n]
#             cy, cx = m // 2, n // 2
#             dist = np.sqrt((x - cx)**2 + (y - cy)**2)
#             mask = (dist >= low_radius) & (dist <= high_radius)
#             return mask.astype(float)
#         
#         # 根据图像尺寸动态调整带通滤波参数
#         if N >= 2048:
#             bandpass_params = [(N//128, N//16), (N//64, N//16)]  # 大图像使用更大的半径
#         elif N >= 1024:
#             bandpass_params = [(N//64, N//8), (N//32, N//8)]     # 中等图像
#         else:
#             bandpass_params = [(N//64, N//8), (N//32, N//8)]     # 小图像
#         
#         for low_radius, high_radius in bandpass_params:
#             freq_shifted = np.fft.fftshift(noisy_gauss_fft)
#             bpf = bandpass_filter(freq_shifted.shape, low_radius, high_radius)
#             band_freq = freq_shifted * bpf
#             band_freq = np.fft.ifftshift(band_freq)
#             band_img = np.fft.ifft2(band_freq)
#             output_filename = image_file.replace('.png', f'_noisy_gauss_bandpass_{low_radius}_{high_radius}.png')
#             plt.imsave(os.path.join('output', output_filename), np.real(band_img), cmap='gray', vmin=0, vmax=255)
#             calculate_and_store_metrics(image_matrix, band_img, image_file, output_filename, f'Gaussian Bandpass ({low_radius}-{high_radius})', all_results)
# 
# 
#         # === 2. 增强相关操作：高通/自适应增强/区域增强 ===
#         for degrade_type in ['blur', 'lowcontrast', 'none']:
#             if degrade_type == 'blur':
#                 degraded_img = add_blur(image_matrix, sigma=None)
#             elif degrade_type == 'lowcontrast':
#                 degraded_img = add_low_contrast(image_matrix, factor=None)
#             else:
#                 degraded_img = image_matrix
#             plt.imsave(os.path.join('output', image_file.replace('.png', f'_degrade_{degrade_type}.png')), degraded_img, cmap='gray', vmin=0, vmax=255)
#             # 优化：none时直接用transformed_matrix_pim
#             if degrade_type == 'none':
#                 degraded_fft = transformed_matrix_pim
#             else:
#                 degraded_fft = mrfft_2d_pim_parallel(
#                     N, a, b, degraded_img,
#                     DFT_a, y_matrices,
#                     xblk=[1 for i in range(12)],
#                     mblk=[1 for i in range(8)],
#                     ablk=[1 for i in range(12)],
#                     bw_e=7
#                 )
#             # 高通锐化
#             freq_shifted = np.fft.fftshift(degraded_fft)
#             def gaussian_lowpass_filter(shape, sigma):
#                 m, n = shape
#                 y, x = np.ogrid[:m, :n]
#                 cy, cx = m // 2, n // 2
#                 h = np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * sigma * sigma))
#                 return h / h.max()
#             
#             # ====== 可调参数设置 ======
#             # 低通滤波器参数
#             sigma_lowpass_list = [N//12, N//8]  # 从小到大，滤波效果从弱到强
#     
#             # 高通滤波器参数
#             sigma_highpass_list = [N//32, N//16]  # 从小到大，边缘效果从强到弱
#     
#             # 锐化增强参数
#             highpass_boost_list = [4.0, 6.0]  # 锐化强度
#             # =========================
# 
#             # 低通滤波处理
#             for sigma_lp in sigma_lowpass_list:
#                 # 低通图
#                 glp = gaussian_lowpass_filter(freq_shifted.shape, sigma_lp)
#                 lowpass_freq = freq_shifted * glp
#                 lowpass_img = np.fft.ifft2(np.fft.ifftshift(lowpass_freq))
#                 output_filename = image_file.replace('.png', f'_degrade_{degrade_type}_lowpass_sigma{sigma_lp}.png')
#                 plt.imsave(
#                     os.path.join('output', output_filename),
#                     np.real(lowpass_img), cmap='gray', vmin=0, vmax=255)
#                 calculate_and_store_metrics(image_matrix, lowpass_img, image_file, output_filename, f'{degrade_type} LPF (sigma={sigma_lp})', all_results)
#             
#             # 高通滤波和锐化处理
#             for sigma_hp in sigma_highpass_list:
#                 # 高通分量
#                 glp = gaussian_lowpass_filter(freq_shifted.shape, sigma_hp)
#                 ghp = 1 - glp
#                 highpass_freq = freq_shifted * ghp
#                 highpass_img = np.fft.ifft2(np.fft.ifftshift(highpass_freq))
#                 output_filename = image_file.replace('.png', f'_degrade_{degrade_type}_highpass_sigma{sigma_hp}.png')
#                 plt.imsave(
#                     os.path.join('output', output_filename),
#                     np.real(np.abs(highpass_img)), cmap='gray', vmin=0, vmax=255)
#                 calculate_and_store_metrics(image_matrix, highpass_img, image_file, output_filename, f'{degrade_type} HPF (sigma={sigma_hp})', all_results)
#                 
#                 # 锐化图像
#                 for boost in highpass_boost_list:
#                     sharpen_freq = freq_shifted * (1 + boost * ghp)
#                     sharpen_img = np.fft.ifft2(np.fft.ifftshift(sharpen_freq))
#                     output_filename = image_file.replace('.png', f'_degrade_{degrade_type}_sharpen_sigma{sigma_hp}_boost{boost}.png')
#                     plt.imsave(
#                         os.path.join('output', output_filename),
#                         np.real(sharpen_img), cmap='gray', vmin=0, vmax=255)
#                     calculate_and_store_metrics(image_matrix, sharpen_img, image_file, output_filename, f'{degrade_type} Sharpen (sigma={sigma_hp}, boost={boost})', all_results)
#             # 区域增强
#             def foveated_filter(shape, center_sigma, edge_sigma, edge_weight=0.3):
#                 m, n = shape
#                 y, x = np.ogrid[:m, :n]
#                 cy, cx = m // 2, n // 2
#                 dist2 = (x - cx)**2 + (y - cy)**2
#                 center = np.exp(-dist2 / (2 * center_sigma**2))
#                 edge = np.exp(-dist2 / (2 * edge_sigma**2))
#                 return center + edge_weight * edge
#             for center_sigma, edge_sigma, edge_weight in [
#                 (N//32, N//4, 0.3), (N//32, N//2, 0.3)
#             ]:
#                 fov_filter = foveated_filter(freq_shifted.shape, center_sigma, edge_sigma, edge_weight)
#                 fov_freq = freq_shifted * fov_filter
#                 fov_freq = np.fft.ifftshift(fov_freq)
#                 fov_img = np.fft.ifft2(fov_freq)
#                 output_filename = image_file.replace('.png', f'_degrade_{degrade_type}_foveated_{center_sigma}_{edge_sigma}_{edge_weight}.png')
#                 plt.imsave(os.path.join('output', output_filename), np.real(fov_img), cmap='gray', vmin=0, vmax=255)
#                 calculate_and_store_metrics(image_matrix, fov_img, image_file, output_filename, f'{degrade_type} Foveated (c_sigma={center_sigma})', all_results)
# 
    
    # 将所有结果保存到CSV文件
    if all_results:
        final_results_df = pd.DataFrame(all_results)
        final_results_df.sort_values(by=['Image_File', 'PSNR'], ascending=[True, False], inplace=True)
        final_results_df.to_csv(os.path.join('output', 'fft_reconstruction_metrics.csv'), index=False)
        print("\nMetrics successfully saved to output/fft_reconstruction_metrics.csv")
    
    print("\nAll processing completed. Results saved to output directory.")
    