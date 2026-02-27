import numpy as np
import math
import csv 
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import copy
import xlrd
import xlwt

from math import log,exp

from get_matrix import get_n_FFT_Matrix
from get_matrix import split_complex_matrices
from core_Rbfft import Rbfft
from core_Rbfft import *

#图像切块 根据阵列大小来,用class 
class cut_cube:
    index = 0#序号
    base = [0,0]#记左上坐标为起始点
    def __init__(self,size):
        self.data = np.zeros((size,size))
        
#图像切块 根据阵列大小来,用class 
class cut_cube_complex:
    index = 0#序号
    base = [0,0]#记左上坐标为起始点
    def __init__(self,size):
        self.data = np.zeros((size,size)) + 1j*np.zeros((size,size))



#计算PSNR峰值信噪比
def Get_complex_PSNR(_Origin,_Processed):
    Origin = _Origin.copy()
    Processed = _Processed.copy()
    MSE = 0
    ALL_column,ALL_row = np.shape(Origin)
    for column in range(ALL_column):
        for row in range(ALL_row):
            MSE += (1./(ALL_column*ALL_row))*((abs(Origin[column,row]-Processed[column,row]))**2)
    PSNR = 10*log((255*255/MSE),10)     
    return(PSNR)

#计算SF空间频率(灰度变化率)
def Get_Pic_SF(_Processed):
    Processed = _Processed.copy()
    ALL_column,ALL_row = np.shape(Processed)
    #行频率和列频率
    RF_2 = 0
    CF_2 = 0
    for column in range(ALL_column - 1):
        for row in range(ALL_row - 1):
            RF_2 += (1./(ALL_column*ALL_row))*((Processed[column,row] - Processed[column + 1,row])**2)
            CF_2 += (1./(ALL_column*ALL_row))*((Processed[column,row] - Processed[column,row + 1])**2)
    RF = math.sqrt(RF_2)
    CF = math.sqrt(CF_2)
    SF = math.sqrt(RF_2+CF_2)
    return(SF)

#计算CC相关系数
def Get_Pic_CC(_Origin,_Processed):
    Origin = _Origin.copy()
    Processed = _Processed.copy()
    ALL_column,ALL_row = np.shape(Processed)
    Numerator = 0
    Denominator_O_2 = 0
    Denominator_P_2 = 0
    Ave_O = 0
    Ave_P = 0
    for column in range(ALL_column):
        for row in range(ALL_row):
            Ave_O +=(1./(ALL_column*ALL_row))*Origin[column,row]
            Ave_P +=(1./(ALL_column*ALL_row))*Processed[column,row]
    for column in range(ALL_column):
        for row in range(ALL_row):
            Numerator += (Origin[column,row] - Ave_O)*(Processed[column,row] - Ave_P)
            Denominator_O_2 += (Origin[column,row] - Ave_O)**2
            Denominator_P_2 += (Processed[column,row] - Ave_P)**2
    CC = Numerator/math.sqrt(Denominator_O_2*Denominator_P_2)
    return(CC)

#计算SSIM结构相关性测度
def Get_Pic_SSIM(_Origin,_Processed):
    Origin = _Origin.copy()
    Processed = _Processed.copy()
    ALL_column,ALL_row = np.shape(Processed)
    Ave_O = 0
    Ave_P = 0
    #计算均值
    for column in range(ALL_column):
        for row in range(ALL_row):
            Ave_O +=(1./(ALL_column*ALL_row))*Origin[column,row]
            Ave_P +=(1./(ALL_column*ALL_row))*Processed[column,row]
    #计算标准差
    SD_O_2 = 0
    SD_P_2 = 0#这两个实际上是方差 后面要开根号
    for column in range(ALL_column):
        for row in range(ALL_row):
            SD_O_2 += (1./(ALL_column*ALL_row))*((Origin[column,row] - Ave_O)**2)
            SD_P_2 += (1./(ALL_column*ALL_row))*((Processed[column,row] - Ave_P)**2)
    SD_O = math.sqrt(abs(SD_O_2))
    SD_P = math.sqrt(abs(SD_P_2))
    #计算协方差
    Cov_O_P = 0
    for column in range(ALL_column):
        for row in range(ALL_row):
            Cov_O_P += (1./(ALL_column*ALL_row))*(Origin[column,row] - Ave_O)*(Processed[column,row] - Ave_P)
    SSIM = 2*Ave_O*Ave_P*2*Cov_O_P/((Ave_O**2+Ave_P**2)*(SD_O**2+SD_P**2))
    return(SSIM)

##读取png文件三个通道的数据  返回阵列
def GET_PNG_DATA(pic_addr):
    image = Image.open(pic_addr)
    array = np.array(image)#array 为有效数据
    return(array)
    #获取原始数据阵列origin_data
    
##图像切块 输入二维数组
def PIC_CUT(origin_data,size):
    column_Flag,row_Flag = 0,0
    ALL_CUT,ALL_CUT_column,ALL_CUT_row = 0,0,0
    column_png,row_png = np.shape(origin_data)
    print(column_png,row_png)
    if(column_png%size == 0):
        if(row_png%size == 0):
            ALL_CUT = int(column_png/size)*int(row_png/size)
            ALL_CUT_column = int(column_png/size)
            ALL_CUT_row = int(row_png/size)
            column_Flag,row_Flag = 0,0
        else:
            ALL_CUT = int(column_png/size)*(int(row_png/size)+1)
            ALL_CUT_column = int(column_png/size)
            ALL_CUT_row = int(row_png/size)+1
            column_Flag,row_Flag = 0,1
    else:
        if(row_png%size == 0):
            ALL_CUT = (int(column_png/size)+1)*int(row_png/size)
            ALL_CUT_column = int(column_png/size)+1
            ALL_CUT_row = int(row_png/size)
            column_Flag,row_Flag = 1,0
        else:
            ALL_CUT = (int(column_png/size)+1)*(int(row_png/size)+1)
            ALL_CUT_column = int(column_png/size)+1
            ALL_CUT_row = int(row_png/size)+1
            column_Flag,row_Flag = 1,1
    Cut_CUBE = []
    Cut_Pieces = 0#序号
    for i in range(ALL_CUT_column):
        for j in range(ALL_CUT_row):
            Cut_CUBE.append(cut_cube(size))
            if((i == ALL_CUT_column - 1) and (column_Flag == 1)):
                if((j == ALL_CUT_row - 1) and (row_Flag == 1)):
                    Cut_CUBE[Cut_Pieces].base = [column_png - size,row_png - size]
                else:
                    Cut_CUBE[Cut_Pieces].base = [column_png - size,j*size]
            else:
                if((j == ALL_CUT_row - 1) and (row_Flag == 1)):
                    Cut_CUBE[Cut_Pieces].base = [i*size,row_png - size]
                else:
                    Cut_CUBE[Cut_Pieces].base = [i*size,j*size]    

            b_column = Cut_CUBE[Cut_Pieces].base[0]
            b_row = Cut_CUBE[Cut_Pieces].base[1]
            Cut_CUBE[Cut_Pieces].data = origin_data[b_column :(b_column+size) ,b_row :(b_row+size)]
            Cut_Pieces+=1
    return(Cut_CUBE)

#将分块还原 输入class 原图像行列数
def Restore(_CUBE_CLASS,COLUMN,ROW):
    CUBE_CLASS = copy.deepcopy(_CUBE_CLASS)
    Piece_size1,Piece_size2 = np.shape(_CUBE_CLASS[0].data)
    Array = np.zeros((COLUMN,ROW)) + 1j*np.zeros((COLUMN,ROW))
    for i in range(len(_CUBE_CLASS)):
        Array[_CUBE_CLASS[i].base[0]:_CUBE_CLASS[i].base[0]+Piece_size1,_CUBE_CLASS[i].base[1]:_CUBE_CLASS[i].base[1]+Piece_size2] = _CUBE_CLASS[i].data
    return(Array)


def RbFFT_Func(_CUBE_CLASS,index):
    INPUT_DATA = copy.deepcopy(_CUBE_CLASS)
    lenth = len(INPUT_DATA)
    size,size = np.shape(INPUT_DATA[0].data)
    #建立空组
    CUBE_complex = []
    for i in range(lenth):
        CUBE_complex.append(cut_cube_complex(size))
        imaginary_part = np.zeros((size,size))
        data = INPUT_DATA[i].data + 1j * imaginary_part
        ####################################################
        Rbfft_result_2D = Rbfft_2D(index,data)#二维数组
        ####################################################
        CUBE_complex[i].base = INPUT_DATA[i].base#基位置复制
        CUBE_complex[i].data = Rbfft_result_2D#结果赋值
    return(CUBE_complex)

def RbFFT_pimpy_Func(_CUBE_CLASS,index):
    INPUT_DATA = copy.deepcopy(_CUBE_CLASS)
    lenth = len(INPUT_DATA)
    size,size = np.shape(INPUT_DATA[0].data)
    #建立空组
    CUBE_complex = []
    for i in range(lenth):
        print(i)
        CUBE_complex.append(cut_cube_complex(size))
        imaginary_part = np.zeros((size,size))
        data = INPUT_DATA[i].data + 1j * imaginary_part
        ####################################################
        Rbfft_result_2D = Rbfft_2D_pim_int(index,data)#二维数组
        ####################################################
        CUBE_complex[i].base = INPUT_DATA[i].base#基位置复制
        CUBE_complex[i].data = Rbfft_result_2D#结果赋值
    return(CUBE_complex)

def standard_FFT_Func(_CUBE_CLASS,index):
    INPUT_DATA = copy.deepcopy(_CUBE_CLASS)
    lenth = len(INPUT_DATA)
    size,size = np.shape(INPUT_DATA[0].data)
    #建立空组
    CUBE_complex = []
    for i in range(lenth):
        CUBE_complex.append(cut_cube_complex(size))
        imaginary_part = np.zeros((size,size))
        data = INPUT_DATA[i].data + 1j * imaginary_part
        ####################################################
        fft_result_2D = np.fft.fft2(data)#二维数组
        ####################################################
        CUBE_complex[i].base = INPUT_DATA[i].base#基位置复制
        CUBE_complex[i].data = fft_result_2D#结果赋值
    return(CUBE_complex)

def standard_IFFT_Func(_CUBE_CLASS_COMPLEX):
    INPUT_DATA = copy.deepcopy(_CUBE_CLASS_COMPLEX)
    lenth = len(INPUT_DATA)
    size,size = np.shape(INPUT_DATA[0].data)
    #建立空组
    CUBE_complex = []
    for i in range(lenth):
        CUBE_complex.append(cut_cube_complex(size))
        imaginary_part = np.zeros((size,size))
        data = INPUT_DATA[i].data
        ####################################################
        ifft_result_2D = np.fft.ifft2(data)#二维数组
        ####################################################
        CUBE_complex[i].base = INPUT_DATA[i].base#基位置复制
        CUBE_complex[i].data = ifft_result_2D#结果赋值
    return(CUBE_complex)


#输出限幅
def Limit_array(_Array,MIN,MAX):
    Array = copy.deepcopy(_Array)
    Column,Row = np.shape(Array)
    for i in range(Column):
        for j in range(Row):
            if(Array[i,j] < MIN):
                Array[i,j] = MIN
            if(Array[i,j] > MAX):
                Array[i,j] = MAX
    return(Array)
#输出频谱图 还是输出多张图吧
def Output_Freq_png(path,string,complex_array_R,complex_array_G,complex_array_B):
    
    Output_ArrayR = abs(np.fft.fftshift(complex_array_R))
    Output_ArrayG = abs(np.fft.fftshift(complex_array_G))
    Output_ArrayB = abs(np.fft.fftshift(complex_array_B))
    sizeA,sizeB = np.shape(Output_ArrayR)
    Output_Array = np.zeros((sizeA,sizeB,3))
    for i in range(sizeA):
        for j in range(sizeB):
            
            Output_Array[i,j,0] = 50*log(Output_ArrayR[i,j]+1,10)
            
            Output_Array[i,j,1] = 50*log(Output_ArrayG[i,j]+1,10)
            
            Output_Array[i,j,2] = 50*log(Output_ArrayB[i,j]+1,10)
    #限幅
    Output_PNG = Image.fromarray(np.uint8(Output_Array))
    Outpath = "%s%s.png" %(path[0:-4],string)
    Output_PNG.save(Outpath)
    
#输出还原图像 
def Output_png(path,string,complex_array_R,complex_array_G,complex_array_B):
    
    Output_ArrayR = Limit_array(abs(complex_array_R),0,255)
    Output_ArrayG = Limit_array(abs(complex_array_G),0,255)
    Output_ArrayB = Limit_array(abs(complex_array_B),0,255)
    sizeA,sizeB = np.shape(Output_ArrayR)
    Output_Array = np.zeros((sizeA,sizeB,3))
    Output_Array[:,:,0] = Output_ArrayR
    Output_Array[:,:,1] = Output_ArrayG
    Output_Array[:,:,2] = Output_ArrayB
    #限幅
    Output_PNG = Image.fromarray(np.uint8(Output_Array))
    Outpath = "%s%s.png" %(path[0:-4],string)
    Output_PNG.save(Outpath)

def Rbfft_process(addr,index):
    cut_index = np.uint8(2**index)
    origin_data = GET_PNG_DATA(addr)
    Pic_COLUMN,Pic_ROW,empty = np.shape(origin_data)
    origin_CUT_R = PIC_CUT(origin_data[:,:,0],cut_index)
    origin_CUT_G = PIC_CUT(origin_data[:,:,1],cut_index)
    origin_CUT_B = PIC_CUT(origin_data[:,:,2],cut_index)
    
    Rbfft_CUBE_R = RbFFT_Func(origin_CUT_R,index)
    Rbfft_CUBE_G = RbFFT_Func(origin_CUT_G,index)
    Rbfft_CUBE_B = RbFFT_Func(origin_CUT_B,index)
    
    ###########################
    cube_len = len(Rbfft_CUBE_R)  
    for i in range(cube_len):
        Output_Freq_png(addr,"_%d号切片Rbfft频谱（左上基点%d,%d）" %(i,Rbfft_CUBE_R[i].base[0],Rbfft_CUBE_R[i].base[1]),\
        Rbfft_CUBE_R[i].data,Rbfft_CUBE_G[i].data,Rbfft_CUBE_B[i].data)  
        Array_Freq_R = np.fft.fftshift(Rbfft_CUBE_R[i].data)
        Array_Freq_G = np.fft.fftshift(Rbfft_CUBE_G[i].data)
        Array_Freq_B = np.fft.fftshift(Rbfft_CUBE_B[i].data)

#         out_addr = "%s_%d号切片Rbfft频域red.csv" %(addr[0:-4],i)
#         with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
#             writer = csv.writer(file)
#             writer.writerows(Array_Freq_R)

#         out_addr = "%s_%d号切片Rbfft频域green.csv" %(addr[0:-4],i)
#         with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
#             writer = csv.writer(file)
#             writer.writerows(Array_Freq_G)

#         out_addr = "%s_%d号切片Rbfft频域blue.csv" %(addr[0:-4],i)
#         with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
#             writer = csv.writer(file)
#             writer.writerows(Array_Freq_B)
    #########################
        
    Result_R = standard_IFFT_Func(Rbfft_CUBE_R)
    Result_G = standard_IFFT_Func(Rbfft_CUBE_G)
    Result_B = standard_IFFT_Func(Rbfft_CUBE_B)
    
    #取整实数
    Array_R = np.uint8(Limit_array(Restore(Result_R,Pic_COLUMN,Pic_ROW).real,0,255))
    Array_G = np.uint8(Limit_array(Restore(Result_G,Pic_COLUMN,Pic_ROW).real,0,255))
    Array_B = np.uint8(Limit_array(Restore(Result_B,Pic_COLUMN,Pic_ROW).real,0,255))  
    Output_png(addr,"Rbfft复原",Array_R,Array_G,Array_B)
    '''
    out_addr = "%s_Rbfft复原red.csv" %(addr[0:-4])
    with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
        writer = csv.writer(file)
        writer.writerows(Array_R)
    
    out_addr = "%s_Rbfft复原green.csv" %(addr[0:-4])
    with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
        writer = csv.writer(file)
        writer.writerows(Array_G)
        
    out_addr = "%s_Rbfft复原blue.csv" %(addr[0:-4])
    with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
        writer = csv.writer(file)
        writer.writerows(Array_B)
    '''    
    PSNR_R = Get_complex_PSNR(origin_data[:,:,0],Array_R)
    PSNR_G = Get_complex_PSNR(origin_data[:,:,1],Array_G)
    PSNR_B = Get_complex_PSNR(origin_data[:,:,2],Array_B)
    
    SSIM_R = Get_Pic_SSIM(origin_data[:,:,0],Array_R)
    SSIM_G = Get_Pic_SSIM(origin_data[:,:,1],Array_G)
    SSIM_B = Get_Pic_SSIM(origin_data[:,:,2],Array_B)
    
    compare_data = [[PSNR_R,PSNR_G,PSNR_B],[SSIM_R,SSIM_G,SSIM_B]]
    out_addr = "%s_Rbfft复原评估.csv" %(addr[0:-4])
    with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
        writer = csv.writer(file)
        writer.writerows(compare_data)

def standardFFT_process(addr,index):
    cut_index = np.uint8(2**index)
    origin_data = GET_PNG_DATA(addr)
    Pic_COLUMN,Pic_ROW,empty = np.shape(origin_data)
    origin_CUT_R = PIC_CUT(origin_data[:,:,0],cut_index)
    origin_CUT_G = PIC_CUT(origin_data[:,:,1],cut_index)
    origin_CUT_B = PIC_CUT(origin_data[:,:,2],cut_index)
    
    FFT_CUBE_R = standard_FFT_Func(origin_CUT_R,index)
    FFT_CUBE_G = standard_FFT_Func(origin_CUT_G,index)
    FFT_CUBE_B = standard_FFT_Func(origin_CUT_B,index)
    
    ###########################
    cube_len = len(FFT_CUBE_R)  
    for i in range(cube_len):
        Output_Freq_png(addr,"_%d号切片标准FFT频谱（左上基点%d,%d）" %(i,FFT_CUBE_R[i].base[0],FFT_CUBE_R[i].base[1]),\
        FFT_CUBE_R[i].data,FFT_CUBE_G[i].data,FFT_CUBE_B[i].data)  
        Array_Freq_R = np.fft.fftshift(FFT_CUBE_R[i].data)
        Array_Freq_G = np.fft.fftshift(FFT_CUBE_G[i].data)
        Array_Freq_B = np.fft.fftshift(FFT_CUBE_B[i].data)

        out_addr = "%s_%d号切片标准FFT频域red.csv" %(addr[0:-4],i)
        with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
            writer = csv.writer(file)
            writer.writerows(Array_Freq_R)
        out_addr = "%s_%d号切片标准FFT频域green.csv" %(addr[0:-4],i)
        with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
            writer = csv.writer(file)
            writer.writerows(Array_Freq_G)
        out_addr = "%s_%d号切片标准FFT频域blue.csv" %(addr[0:-4],i)
        with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
            writer = csv.writer(file)
            writer.writerows(Array_Freq_B)
    #########################
    
    Result_R = standard_IFFT_Func(FFT_CUBE_R)
    Result_G = standard_IFFT_Func(FFT_CUBE_G)
    Result_B = standard_IFFT_Func(FFT_CUBE_B)
    
    #取整实数
    Array_R = np.uint8(Limit_array(Restore(Result_R,Pic_COLUMN,Pic_ROW).real,0,255))
    Array_G = np.uint8(Limit_array(Restore(Result_G,Pic_COLUMN,Pic_ROW).real,0,255))
    Array_B = np.uint8(Limit_array(Restore(Result_B,Pic_COLUMN,Pic_ROW).real,0,255))  
    Output_png(addr,"标准FFT复原",Array_R,Array_G,Array_B)
    
    out_addr = "%s_标准FFT复原red.csv" %(addr[0:-4])
    with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
        writer = csv.writer(file)
        writer.writerows(Array_R)
    
    out_addr = "%s_标准FFT复原green.csv" %(addr[0:-4])
    with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
        writer = csv.writer(file)
        writer.writerows(Array_G)
        
    out_addr = "%s_标准FFT复原blue.csv" %(addr[0:-4])
    with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
        writer = csv.writer(file)
        writer.writerows(Array_B)
      
    PSNR_R = Get_complex_PSNR(origin_data[:,:,0],Array_R)
    PSNR_G = Get_complex_PSNR(origin_data[:,:,1],Array_G)
    PSNR_B = Get_complex_PSNR(origin_data[:,:,2],Array_B)
    
    SSIM_R = Get_Pic_SSIM(origin_data[:,:,0],Array_R)
    SSIM_G = Get_Pic_SSIM(origin_data[:,:,1],Array_G)
    SSIM_B = Get_Pic_SSIM(origin_data[:,:,2],Array_B)
    
    compare_data = [[PSNR_R,PSNR_G,PSNR_B],[SSIM_R,SSIM_G,SSIM_B]]
    out_addr = "%s_标准FFT复原评估.csv" %(addr[0:-4])
    with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
        writer = csv.writer(file)
        writer.writerows(compare_data)



def Rbfft_pimpy_process(addr,index):
    cut_index = np.uint8(2**index)
    origin_data = GET_PNG_DATA(addr)
    Pic_COLUMN,Pic_ROW,empty = np.shape(origin_data)
    origin_CUT_R = PIC_CUT(origin_data[:,:,0],cut_index)
    origin_CUT_G = PIC_CUT(origin_data[:,:,1],cut_index)
    origin_CUT_B = PIC_CUT(origin_data[:,:,2],cut_index)
    
    Rbfft_CUBE_R = RbFFT_pimpy_Func(origin_CUT_R,index)
    Rbfft_CUBE_G = RbFFT_pimpy_Func(origin_CUT_G,index)
    Rbfft_CUBE_B = RbFFT_pimpy_Func(origin_CUT_B,index)
    
    ###########################
    cube_len = len(Rbfft_CUBE_R)  
    for i in range(cube_len):
        Output_Freq_png(addr,"_%d号切片pim频谱（左上基点%d,%d）" %(i,Rbfft_CUBE_R[i].base[0],Rbfft_CUBE_R[i].base[1]),\
        Rbfft_CUBE_R[i].data,Rbfft_CUBE_G[i].data,Rbfft_CUBE_B[i].data)  
        Array_Freq_R = np.fft.fftshift(Rbfft_CUBE_R[i].data)
        Array_Freq_G = np.fft.fftshift(Rbfft_CUBE_G[i].data)
        Array_Freq_B = np.fft.fftshift(Rbfft_CUBE_B[i].data)

        out_addr = "%s_%d号切片pim频域red.csv" %(addr[0:-4],i)
        with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
            writer = csv.writer(file)
            writer.writerows(Array_Freq_R)
        out_addr = "%s_%d号切片pim频域green.csv" %(addr[0:-4],i)
        with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
            writer = csv.writer(file)
            writer.writerows(Array_Freq_G)
        out_addr = "%s_%d号切片pim频域blue.csv" %(addr[0:-4],i)
        with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
            writer = csv.writer(file)
            writer.writerows(Array_Freq_B)

        
    Result_R = standard_IFFT_Func(Rbfft_CUBE_R)
    Result_G = standard_IFFT_Func(Rbfft_CUBE_G)
    Result_B = standard_IFFT_Func(Rbfft_CUBE_B)
    
    #取整实数
    Array_R = np.int32(Limit_array(Restore(Result_R,Pic_COLUMN,Pic_ROW).real,0,255))
    Array_G = np.int32(Limit_array(Restore(Result_G,Pic_COLUMN,Pic_ROW).real,0,255))
    Array_B = np.int32(Limit_array(Restore(Result_B,Pic_COLUMN,Pic_ROW).real,0,255))    
    Output_png(addr,"pim复原",Array_R,Array_G,Array_B)
    
    out_addr = "%s_pim复原red.csv" %(addr[0:-4])
    with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
        writer = csv.writer(file)
        writer.writerows(Array_R)
    
    out_addr = "%s_pim复原green.csv" %(addr[0:-4])
    with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
        writer = csv.writer(file)
        writer.writerows(Array_G)
        
    out_addr = "%s_pim复原blue.csv" %(addr[0:-4])
    with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
        writer = csv.writer(file)
        writer.writerows(Array_B)
     
    PSNR_R = Get_complex_PSNR(origin_data[:,:,0],Array_R)
    PSNR_G = Get_complex_PSNR(origin_data[:,:,1],Array_G)
    PSNR_B = Get_complex_PSNR(origin_data[:,:,2],Array_B)
    
    SSIM_R = Get_Pic_SSIM(origin_data[:,:,0],Array_R)
    SSIM_G = Get_Pic_SSIM(origin_data[:,:,1],Array_G)
    SSIM_B = Get_Pic_SSIM(origin_data[:,:,2],Array_B)
    
#     PSNR_R = Get_complex_PSNR(origin_data[:,:,0],Restore(Result_R,Pic_COLUMN,Pic_ROW).real)
#     PSNR_G = Get_complex_PSNR(origin_data[:,:,1],Restore(Result_G,Pic_COLUMN,Pic_ROW).real)
#     PSNR_B = Get_complex_PSNR(origin_data[:,:,2],Restore(Result_B,Pic_COLUMN,Pic_ROW).real)
    
#     SSIM_R = Get_Pic_SSIM(origin_data[:,:,0],Restore(Result_R,Pic_COLUMN,Pic_ROW).real)
#     SSIM_G = Get_Pic_SSIM(origin_data[:,:,1],Restore(Result_G,Pic_COLUMN,Pic_ROW).real)
#     SSIM_B = Get_Pic_SSIM(origin_data[:,:,2],Restore(Result_B,Pic_COLUMN,Pic_ROW).real)
    
    
    
    compare_data = [[PSNR_R,PSNR_G,PSNR_B],[SSIM_R,SSIM_G,SSIM_B]]
    out_addr = "%s_pim复原评估.csv" %(addr[0:-4])
    with open(out_addr,'w',encoding = 'utf-8',newline='') as file:#newline='' 防止自动换行
        writer = csv.writer(file)
        writer.writerows(compare_data)



'''
xlspath1 = "C:\\Users\\kumal\\Desktop\\Rbfft\\simdata\\切片16\\Rbfft_pim\\95006.png"
# Rbfft_process(xlspath1,4)
# standardFFT_process(xlspath1,4)
Rbfft_pimpy_process(xlspath1,4)
'''




