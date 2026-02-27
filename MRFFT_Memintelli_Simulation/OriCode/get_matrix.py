import math
import numpy as np


def get_DFT_Matrix(a):
    pi = math.pi
    M = a
    W = np.exp((2 * pi / M) * 1j)
    # print('W',W)
    # np.arrange默认起点为0，步长为1
    nature = np.arange(M)
    # print('nature',nature)
    # np.ones()函数返回给定形状和数据类型的新数组，其中元素的值设置为1。
    DFT_Matrix = np.ones([M, M], complex)
    # print('DFT_Matrix',DFT_Matrix)
    for row in range(M):
        # **：代表乘方
        DFT_Matrix[row] = W ** (-nature * (row))
    re_M = np.real(DFT_Matrix)
    im_M = np.imag(DFT_Matrix)
    # print(re_M)

    return re_M, im_M, DFT_Matrix


def get_IDFT_Matrix(a):
    pi = math.pi
    M = a
    W = np.exp((2 * pi / M) * 1j)
    # print('W',W)
    # np.arrange默认起点为0，步长为1
    nature = np.arange(M)
    # print('nature',nature)
    # np.ones()函数返回给定形状和数据类型的新数组，其中元素的值设置为1。
    IDFT_Matrix = np.ones([M, M], complex)
    # print('DFT_Matrix',DFT_Matrix)
    for row in range(M):
        # **：代表乘方;没有加1/M
        IDFT_Matrix[row] = W ** (nature * (row)) 
    re_IM = np.real(IDFT_Matrix)
    im_IM = np.imag(IDFT_Matrix)

    return re_IM, im_IM, IDFT_Matrix


# 获得包含所有权重值的FFT矩阵
def get_FFT_Matrix(a):
    pi = math.pi
    W = np.exp(-(2 * pi / a) * 1j)
    # 获得FFT权重矩阵，第一行全为1，第二行为DFT矩阵第二行的前a/2项
    b = a//2
    FFT_M_p = np.zeros((2, b), dtype=complex)
    FFT_M_p[0, :] = 1 + 0j
    for i in range(b):
        c = W ** i

        d = c.real
        e = c.imag

        if abs(d) < 1e-8:
            d = 0
        if abs(e) < 1e-8:
            e = 0

        c = complex(d, e)

        FFT_M_p[1, i] = c

    # 将第二行取反得到负矩阵
    FFT_M_n = np.copy(FFT_M_p)
    FFT_M_n[1, :] = -FFT_M_n[1, :]
    #print(FFT_M_p)

    return FFT_M_p, FFT_M_n


def get_IFFT_Matrix(a):
    # 先得到a点IDFT的矩阵
    re_M_IDFT, im_M_IDFT, IDFT_Matrix = get_IDFT_Matrix(a)
    # 获得IFFT权重矩阵的实数部分，第一行全为1，第二行为DFT矩阵第二行的前a/2项
    IFFT_M_p = np.zeros((2, a//2))
    IFFT_M_p[0, :] = 1 + 0j
    IFFT_M_p[1, :] = IDFT_Matrix[1, :a//2]
    # 将第二行取反得到负矩阵
    IFFT_M_n = np.copy(IFFT_M_p)
    IFFT_M_n[1, :] = -IFFT_M_n[1, :]

    return IFFT_M_p, IFFT_M_n


# 根据所得的包含所有权重值的FFT矩阵，将矩阵按蝶形运算所需分为N个
def get_n_FFT_Matrix(N, a):
    matrices_p = []
    matrices_n = []
    FFT_M_p, FFT_M_n = get_FFT_Matrix(a)
    b = a//2
    for i in range(1, N + 1):
        new_matrix_re_p = np.copy(FFT_M_p)
        new_matrix_re_n = np.copy(FFT_M_n)
        # 定义间隔
        if i == 1:
            interval = 1  # 第一个矩阵，第二行全为1
            new_matrix_re_p[1, :] = 1 + 0j
            new_matrix_re_n[1, :] = -1 - 0j
        else:
            interval = b // (2 ** (i-1))
            indices = [(j * interval) % b for j in range(b)]
            # print(indices)
            indices = sorted(indices)
            # 按计算得到的索引填充第二行
            new_matrix_re_p[1, :] = FFT_M_p[1, indices]
            new_matrix_re_n[1, :] = FFT_M_n[1, indices]
        matrices_p.append(new_matrix_re_p)
        matrices_n.append(new_matrix_re_n)
    # print(matrices_p)

    return matrices_p, matrices_n


# 将复数矩阵分为实数部分和虚数部分
def split_complex_matrices(matrices):
    real_matrices = []
    imag_matrices = []

    for matrix in matrices:
        real_matrices.append(matrix.real)
        imag_matrices.append(matrix.imag)

    return real_matrices, imag_matrices

'''
matrices_p, matrices_n = get_n_FFT_Matrix(3, 8)
real_matrices_p, imag_matrices_p = split_complex_matrices(matrices_p)
real_matrices_n, imag_matrices_n = split_complex_matrices(matrices_n)
print(real_matrices_p)
print(imag_matrices_p)
'''