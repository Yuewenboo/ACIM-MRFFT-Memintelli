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

# memmatint = bitslicedpe(mode='csv', HGS=1e-4, LGS=1e-5, g_level=2, var=0.05, vnoise = 0, wire_resistance=0, rdac=2048, radc=1024, vread=0.2, array_size=(128, 128), N=128, D=2000, M=9000, Q=18000)
memmatint = bitslicedpe(mode='circuit', HGS=1e-4, LGS=1e-5, g_level=2, var=0.05, vnoise = 0, wire_resistance=0, rdac=2048, radc=1024, vread=0.2, array_size=(32, 32), N=32, D=2000, M=9000, Q=18000)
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
    reordered_indices = np.zeros(N, dtype=int)
    reordered_data = np.zeros(N)

    for n in range(N):
        n1 = n // a  # Index corresponding to radix a
        n0 = n % a   # Index corresponding to radix b
        reordered_indices[n] = n0 * b + n1  # Reordered index
        reordered_data[n] = A[reordered_indices[n]]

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
    
    # 预分配内存
    A_re = np.real(A)
    A_im = np.imag(A)
    B = np.zeros_like(A, dtype=complex)
    B_re_result = np.zeros_like(A)
    B_im_result = np.zeros_like(A)
    DFT_a_re = np.real(DFT_a)
    DFT_a_im = np.imag(DFT_a)
    
    # 使用优化后的批处理大小
    batch_size = BATCH_SIZE_SMALL
    
    # 批量处理
    for i in range(0, b, batch_size):
        end_idx = min(i + batch_size, b)
        B_re_result[i:end_idx] = memmatint.MapReduceDot(A_re[i:end_idx], DFT_a_re, xblk, mblk) - \
                                memmatint.MapReduceDot(A_im[i:end_idx], DFT_a_im, xblk, mblk)
        B_im_result[i:end_idx] = memmatint.MapReduceDot(A_re[i:end_idx], DFT_a_im, xblk, mblk) + \
                                memmatint.MapReduceDot(A_im[i:end_idx], DFT_a_re, xblk, mblk)
    
    B = np.where(np.abs(B_re_result) < 1e-8, 0, B_re_result) + \
        1j * np.where(np.abs(B_im_result) < 1e-8, 0, B_im_result)
    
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

# 如果需要PIM版本，可以实现如下版本：
def mrfft_2d_pim(N, a, b, INPUT_matrix, DFT_a, y_matrices, xblk=[1 for i in range(10)], mblk=[1 for i in range(10)],ablk=[1 for i in range(10)], bw_e=5):
    
    result_row = np.zeros(INPUT_matrix.shape) + 1j* np.zeros(INPUT_matrix.shape)
    for i in range(len(INPUT_matrix)):
        print(f'第{i}行')
        result_buf = mrfft_pim(N,a,b,INPUT_matrix[i,:],DFT_a, y_matrices, xblk, mblk, ablk, bw_e)
        result_row[i,:] = result_buf
    #再列变换 注意转置
    result = np.zeros(INPUT_matrix.shape) + 1j* np.zeros(INPUT_matrix.shape)
    ablk = [1 for i in range(16)]
    for i in range(len(INPUT_matrix[0])):
        print(f'第{i}列')
        result_buf_re = mrfft_pim(N,a,b,np.real(result_row[:,i]),DFT_a, y_matrices, xblk, mblk, ablk, bw_e)#转置了一下
        result_buf_im = mrfft_pim(N,a,b,np.imag(result_row[:,i]),DFT_a, y_matrices, xblk, mblk, ablk, bw_e)
        result[:,i] = result_buf_re + result_buf_im*1j
    return result

def mrifft_2d_pim_parallel(N, a, b, INPUT_matrix, IDFT_a, y_matrices, xblk=[1 for i in range(10)], mblk=[1 for i in range(10)],ablk=[1 for i in range(10)], bw_e=5):
    """
    使用PIM实现的并行二维混合基数IFFT
    """
    result_row = np.zeros(INPUT_matrix.shape, dtype=complex)
    result = np.zeros(INPUT_matrix.shape, dtype=complex)
    
    # 只创建一个进程池，用于所有处理
    with Pool(processes=CPU_CORES) as pool:
        # 处理行
        batch_size = BATCH_SIZE_LARGE
        total_rows = len(INPUT_matrix)
        
        # 预先准备所有行的参数
        all_args_rows = [(j, N, a, b, INPUT_matrix[j,:], IDFT_a, y_matrices, xblk, mblk, ablk, bw_e) 
                        for j in range(total_rows)]
        
        # 使用imap处理所有行
        for i, result_buf in enumerate(tqdm(
            pool.imap(process_row_i, all_args_rows),
            total=total_rows,
            desc="处理行",
            unit="行"
        )):
            result_row[i,:] = result_buf
        
        # 处理列
        total_cols = len(INPUT_matrix[0])
        
        # 预先准备所有列的参数
        all_args_cols = [(j, N, a, b, result_row[:,j], IDFT_a, y_matrices, xblk, mblk, ablk, bw_e) 
                        for j in range(total_cols)]
        
        # 使用imap处理所有列
        for i, result_buf in enumerate(tqdm(
            pool.imap(process_row_i, all_args_cols),
            total=total_cols,
            desc="处理列",
            unit="列"
        )):
            result[:,i] = result_buf
    
    return result

def process_row_i(args):
    i, N, a, b, data, DFT_a, y_matrices, xblk, mblk, ablk, bw_e = args
    result_buf = mrifft_pim(N,a,b,data,DFT_a, y_matrices,xblk,mblk,ablk,bw_e)
    return result_buf

# #并行化   
if __name__ == '__main__':
    freeze_support()
    
    # 定义输入文件夹路径
    #input_folder = 'input'
    input_folder = 'liver_slices'
    
    # 创建结果DataFrame来存储PSNR和SSIM
    results_df = pd.DataFrame(columns=['Image_Name', 'PSNR', 'SSIM'])
    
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
        image_matrix = image_matrix[:N, :N]  # 确保尺寸符合要求
        
        # 进行FFT变换
        transformed_matrix_numpy = np.fft.fft2(image_matrix)
        
        # 进行IFFT变换（使用PIM方法）
        reconstructed_matrix_pim = mrifft_2d_pim_parallel(
            N, a, b, transformed_matrix_numpy, 
            IDFT_a, y_matrices_i, 
            xblk=[1 for i in range(12)], 
            mblk=[1 for i in range(8)],
            ablk=[1 for i in range(12)],
            bw_e=7
        )
        
        # 计算PSNR和SSIM
        psnr = Get_complex_PSNR(image_matrix, reconstructed_matrix_pim)
        ssim = Get_Pic_SSIM(image_matrix, reconstructed_matrix_pim)
        
        # 保存结果到DataFrame
        results_df = pd.concat([results_df, pd.DataFrame({
            'Image_Name': [image_file],
            'PSNR': [psnr],
            'SSIM': [ssim]
        })], ignore_index=True)
        
        # 保存重构图像
        plt.imsave(
            image_file,  # 保存在当前目录
            np.real(reconstructed_matrix_pim),
            cmap='gray',
            vmin=0,
            vmax=255
        )
        
        print(f"Completed {image_file}: PSNR = {psnr:.2f}, SSIM = {ssim:.4f}")
    
    # 保存指标结果到CSV文件
    results_df.to_csv('fft_reconstruction_metrics.csv', index=False)
    print("\nAll processing completed. Results saved to fft_reconstruction_metrics.csv")
    
    # 显示汇总统计信息
    print("\nSummary Statistics:")
    print(f"Average PSNR: {results_df['PSNR'].mean():.2f}")
    print(f"Average SSIM: {results_df['SSIM'].mean():.4f}")


#非并行化
# if __name__ == '__main__':
#     # 定义输入文件夹路径
#     input_folder = 'liver_slices'
#     
#     # 创建结果DataFrame来存储PSNR和SSIM
#     results_df = pd.DataFrame(columns=['Image_Name', 'PSNR', 'SSIM'])
#     
#     # 获取文件夹中所有PNG图片
#     image_files = [f for f in os.listdir(input_folder) if f.endswith('.png')]
#     image_files.sort()  # 按文件名排序
#     
#     # 设置FFT参数
#     N = 512
#     a = 16
#     b = 32
#     
#     # 生成变换矩阵
#     DFT_a, y_matrices = generate_matrices(a, b)
#     IDFT_a, y_matrices_i = generate_inverse_matrices(a, b)
#     
#     # 处理每张图片
#     for image_file in image_files:
#         print(f"Processing {image_file}...")
#         
#         # 读取图片
#         image_path = os.path.join(input_folder, image_file)
#         image = Image.open(image_path).convert('L')
#         image_matrix = np.array(image)
#         image_matrix = image_matrix[:N, :N]  # 确保尺寸符合要求
#         
#         # 进行FFT变换
#         transformed_matrix_numpy = np.fft.fft2(image_matrix)
#         
#         # 进行IFFT变换（使用PIM方法）
#         reconstructed_matrix_pim = mrifft_2d_pim(
#             N, a, b, transformed_matrix_numpy, 
#             IDFT_a, y_matrices_i, 
#             xblk=[1 for i in range(9)], 
#             mblk=[1 for i in range(8)],
#             ablk=[1 for i in range(9)],
#             bw_e=7
#         )
# 
#         # 计算PSNR和SSIM
#         psnr = Get_complex_PSNR(image_matrix, reconstructed_matrix_pim)
#         ssim = Get_Pic_SSIM(image_matrix, reconstructed_matrix_pim)
#         
#         # 保存结果到DataFrame
#         results_df = pd.concat([results_df, pd.DataFrame({
#             'Image_Name': [image_file],
#             'PSNR': [psnr],
#             'SSIM': [ssim]
#         })], ignore_index=True)
#         
#         # 保存重构图像
#         plt.imsave(
#             image_file,  # 保存在当前目录
#             np.real(reconstructed_matrix_pim),
#             cmap='gray',
#             vmin=0,
#             vmax=255
#         )
#         
#         print(f"Completed {image_file}: PSNR = {psnr:.2f}, SSIM = {ssim:.4f}")
#     
#     # 保存指标结果到CSV文件
#     results_df.to_csv('fft_reconstruction_metrics.csv', index=False)
#     print("\nAll processing completed. Results saved to fft_reconstruction_metrics.csv")
#     
#     # 显示汇总统计信息
#     print("\nSummary Statistics:")
#     print(f"Average PSNR: {results_df['PSNR'].mean():.2f}")
#     print(f"Average SSIM: {results_df['SSIM'].mean():.4f}")