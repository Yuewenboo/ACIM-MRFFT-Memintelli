import numpy as np 
from mpimpy.crossbar import crossbar
from datetime import datetime
import os
import pandas as pd
import random
from tqdm import tqdm
import numba
from numba.core import types
from numba.typed import Dict

@numba.njit
def _bin_array_to_int(arr):
    """
    A Numba-jitted function to quickly convert a binary numpy array to an integer.
    """
    res = 0
    # Equivalent to int(''.join(map(str, arr)), 2) but much faster
    for i in range(arr.shape[0]):
        res = (res << 1) | arr[i]
    return res

@numba.njit
def _process_vector_matrix_numba(vec, mat, N, D, M, Q, C, cache):
    """
    Numba-accelerated version of process_vector_matrix.
    """
    result = np.zeros(N)
    
    for col in range(N):
        sum_result = 0
        for i in range(0, N, 4):
            vec_group = vec[i:i+4]
            mat_group = mat[i:i+4, col]
            
            # Convert binary groups to integers for cache lookup
            a_int = _bin_array_to_int(vec_group.astype(np.int64))
            b_int = _bin_array_to_int(mat_group.astype(np.int64))
            
            key = (a_int, b_int)
            
            # Get result from cache. np.random.choice is not supported in nopython mode,
            # so we use a simple indexing trick for randomness.
            value_list = cache.get(key, np.array([0.0]))
            # A simple way to get a random element without np.random
            idx = (i + col) % len(value_list)
            group_result = value_list[idx]
            sum_result += group_result
        
        sum_result -= D * C
        
        if sum_result <= M:
            result[col] = 0
        else:
            # Equivalent to min(level + 1, np.ceil((sum_result - M) / Q))
            # but avoids potential float issues and is njit-friendly.
            level = (sum_result - M) / Q
            result[col] = min(int(level) + 1, np.ceil(level))
            
    return result

class bitslicedpe:
    
    def __init__(
        self, 
        mode='circuit',  # 'circuit' or 'csv'
        HGS=1e-5, LGS=1e-7, g_level=16, var=0.05, vnoise=0.05, wire_resistance=2.93, 
        rdac=256, radc=1024, vread=0.2, array_size=(32, 32),
        N=8, D=10, M=100, Q=50, csv_output_scaler=1.0):  # 新增参数
        
        self.mode = mode
        # 原始电路模式参数
        self.HGS = HGS 
        self.LGS = LGS 
        self.g_level = g_level 
        self.var = var 
        self.vnoise = vnoise
        self.wire_resistance = wire_resistance 
        self.rdac = rdac 
        self.radc = radc 
        self.vread = vread 
        self.array_size = array_size 
        self.counter = 0
        
        # 新增CSV模式参数
        if mode == 'csv':
            assert N % 4 == 0, "N must be a multiple of 4"
            self.N = N
            self.D = D
            self.M = M
            self.Q = Q
            self.csv_output_scaler = csv_output_scaler # 保存缩放因子
            # Use a Numba typed Dict for performance
            self.csv_cache = Dict.empty(
                key_type=types.UniTuple(types.int64, 2),
                value_type=types.float64[:]
            )
            self._preload_all_csvs() # 初始化时预加载所有数据
        
    def _preload_all_csvs(self):
        """
        在初始化时一次性预加载所有CSV文件到Numba Typed Dict中。
        """
        csv_dir = os.path.join(os.path.dirname(__file__), 'py2c/csv_files')
        if not os.path.isdir(csv_dir):
            print(f"Warning: CSV directory not found at {csv_dir}. CSV mode will not work.")
            return

        all_files = [f for f in os.listdir(csv_dir) if f.endswith('.csv')]
        print("Preloading all CSV data into memory for Numba...")
        for filename in tqdm(all_files, desc="Preloading CSVs"):
            key_str = filename[:-4]
            try:
                a_str, b_str = key_str.split('_')
                # Convert binary strings to integer keys
                a_int = int(a_str, 2)
                b_int = int(b_str, 2)
                cache_key = (a_int, b_int)

                file_path = os.path.join(csv_dir, filename)
                df = pd.read_csv(file_path, header=None)
                # Store values as float64 numpy arrays for Numba
                self.csv_cache[cache_key] = np.array(df[0].tolist(), dtype=np.float64)
            except (ValueError, pd.errors.EmptyDataError):
                # Handle malformed filenames or empty files
                continue
            except Exception as e:
                print(f"Error reading {filename}: {e}")

    def __QuantMap(self, mat, blk=[1, 1, 2, 4]):
        # 原始QuantMap函数保持不变
        assert blk[0]==1
        bits = np.sum(blk)
        n_blk = len(blk)
        
        if np.max(np.abs(mat)) == 0:
            data_int = np.zeros((n_blk, mat.shape[0], mat.shape[1]))
        else:
            matq = np.round(mat/np.max(np.abs(mat)) * (2**(bits-1)-1))
            matq[np.where(matq<0)] = 2**bits + matq[np.where(matq<0)]
            matq = matq.astype('int')
            data_int = np.zeros((n_blk, mat.shape[0], mat.shape[1]))

            b = 0
            for i in range(n_blk):
                data_int[i,:,:] = ((matq-matq%2**b)%2**(b+blk[-1-i]))>>b
                b+=blk[-1-i]
            
        return data_int

    def BitSliceVMM(self, xin, matin, xblk=[1,1,2,4], mblk=[1,1,2,4]):     
        
        if len(xin.shape)==1: 
            x = xin.reshape((1, len(xin)))
        else:
            x = xin*1
            
        if len(matin.shape)==1: 
            mat = matin.reshape((1, len(matin))).T
        else:
            mat = matin*1

        mdata = self.__QuantMap(mat, blk=mblk) 
        xdata = self.__QuantMap(x, blk=xblk) 
        
        mbits = np.sum(mblk) 
        xbits = np.sum(xblk) 
        
        n_mblk = len(mblk) 
        n_xblk = len(xblk) 
        
        out = np.zeros((mat.shape[0], x.shape[1]))
        wi = 0
        
        for i in range(n_xblk):
            out1 = np.zeros((mat.shape[0], x.shape[1]))
            wj = 0
            
            for j in range(n_mblk): 
                if j==(n_mblk-1): 
                    out1 = out1 - np.dot(xdata[i,:, :], mdata[j ,:, :])*2**wj
                else:
                    out1 = out1 + np.dot(xdata[i,:, :], mdata[j ,:, :])*2**wj
                
                wj += mblk[-1-j]
                
            if i==(n_xblk-1):
                out = out - out1*2**wi

            else:
                out = out + out1*2**wi

            # print(2**wi)    
            wi += xblk[-1-i] 

        mid_result = out*np.max(np.abs(mat))*np.max(np.abs(x))/(2**(mbits-1)-1)/(2**(xbits-1)-1)

        if (len(xin.shape)==1) or (len(mat.shape)==1):
            final_result = mid_result.reshape(-1)
        else:
            final_result = mid_result
            
        return final_result

    # 原始电路模式函数
    def Num2V(self, xint, xmax):
        vout = self.vread * np.round(xint/xmax * (self.rdac-1))/(self.rdac-1)
        return vout
    
    def Num2R(self, matint, mmax):
        Q_G = (self.HGS-self.LGS)/(self.g_level-1) 
        mat_gq = np.round(matint*(self.g_level-1)/mmax) 
        G = mat_gq * Q_G + self.LGS 
        r = np.random.lognormal(0, self.var, size=matint.shape) 
        G = G * r
        return G

    def __dot_singleblk(self, Vin, G, xmax, mmax, wire_factor=False): 
        if wire_factor: 
            I = crossbar.hdot(Vin, 1/G, self.wire_resistance) - crossbar.hdot(Vin, 1/self.LGS*np.ones_like(G), self.wire_resistance)
            maxV = self.vread*np.ones(Vin.shape[1]) 
            minR = 1/self.HGS * np.ones(G.shape[0]) 
            maxR = 1/self.LGS * np.ones(G.shape[0]) 
            adcRef = crossbar.hdot(maxV, minR.reshape(len(minR), 1), self.wire_resistance) - crossbar.hdot(maxV, maxR.reshape(len(maxR), 1), self.wire_resistance)
        else:
            I = np.dot(Vin, G - self.LGS)     
            adcRef = (self.HGS - self.LGS) * self.vread * Vin.shape[1]   
        
        Iq = np.round(I/adcRef * (self.radc-1)) / (self.radc-1) 
        QG = (self.HGS - self.LGS) / (self.g_level-1) 
        Num = np.round(Iq / QG / self.vread / (self.g_level-1) * xmax * mmax * adcRef)   
        return Num 
    
    # 新增CSV模式相关函数
    def get_group_result(self, a, b):
        pass

    def process_vector_matrix(self, vec, mat):
        #assert len(vec) == self.N and mat.shape == (self.N, self.N), \
        #    f"Input dimensions must be 1x{self.N} and {self.N}x{self.N}"
        C = np.count_nonzero(vec)
        # Call the fast Numba-jitted version
        return _process_vector_matrix_numba(vec, mat, self.N, self.D, self.M, self.Q, C, self.csv_cache)
    
    def process_matrix_matrix(self, x, mat):
        # assert x.shape[1] == self.N and mat.shape[0] == self.N, \
        #     f"Input dimensions must be {self.N}x{self.N}"
        
        result = np.zeros((x.shape[0], mat.shape[1]))
        for i in range(x.shape[0]):
            result[i] = self.process_vector_matrix(x[i], mat)
        
        return result
    
    def process_vector_matrix1(self, vec, mat):
        #assert len(vec) == self.N and mat.shape == (self.N, self.N), \
        #    f"Input dimensions must be 1x{self.N} and {self.N}x{self.N}"
        
        C = np.count_nonzero(vec)
        result = np.zeros(self.N)
        
        for col in range(self.N):
            sum_result = 0
            for i in range(0, self.N, 4):
                vec_group = vec[i:i+4]
                mat_group = mat[i:i+4, col]
                a = ''.join(map(str, vec_group.astype(int)))
                b = ''.join(map(str, mat_group.astype(int)))
                group_result = self.get_group_result(a, b)
                sum_result += group_result

            sum_result -= self.D * C
            result[col] = sum_result
      
        return result    

    def process_matrix_matrix1(self, x, mat,xmax, mmax):
        # assert x.shape[1] == self.N and mat.shape[0] == self.N, \
        #     f"Input dimensions must be {self.N}x{self.N}"
        
        result = np.zeros((x.shape[0], mat.shape[1]))

        for i in range(x.shape[0]):
            result[i] = self.process_vector_matrix1(x[i], mat)

        level = 10^(-9)
        I = result*level
        adcRef = (self.HGS - self.LGS) * self.vread * x.shape[1] 
        Iq = np.round(I/adcRef * (self.radc-1)) / (self.radc-1)
        QG = self.Q * level
        Num = np.round(Iq / QG * xmax * mmax * adcRef)

        return Num
            
    
    def __dot(self, x, mat, xblk=[1,1,2,4], mblk=[1,1,2,4], wire_factor=False):
        xint = self.__QuantMap(x, blk=xblk)
        # print('xint',xint)
        matint = self.__QuantMap(mat, blk=mblk)
        # print('matint',matint)
        xbits = np.sum(xblk) 
        mbits = np.sum(mblk) 
        n_mblk = len(mblk)
        n_xblk = len(xblk)
        out = np.zeros((x.shape[0], mat.shape[1])) 
        wi = 0 
        
        if self.mode == 'circuit':
            for i in range(n_mblk): 
                #print(f'mat第{i+1}组')
                G = self.Num2R(matint[i,:, :], 2**mblk[-1-i]-1)
                out1 = np.zeros((x.shape[0], mat.shape[1])) 
                wj = 0 

                for j in range(n_xblk):
                    #print(f'x第{j+1}组') 
                    Vin = self.Num2V(xint[j ,:, :], 2**xblk[-1-j]-1)

                    if j==(n_xblk-1): 
                        out1 = out1 - self.__dot_singleblk(Vin, G, 2**xblk[-1-j]-1, 2**mblk[-1-i]-1, wire_factor) *2**wj
                        #print('1',out1)
                    else: 
                        out1 = out1 + self.__dot_singleblk(Vin, G, 2**xblk[-1-j]-1, 2**mblk[-1-i]-1, wire_factor) *2**wj
                        #print('2',out1)

                    wj += xblk[-1-j] 

                if i==(n_mblk-1):
                    out = out - out1*2**wi
                else:
                    out = out + out1*2**wi

                wi += mblk[-1-i]
            return out*np.max(np.abs(x))*np.max(np.abs(mat))/(2**(xbits-1)-1)/(2**(mbits-1)-1)
        
        else:  # CSV模式
            for i in range(n_mblk): 
                #print(f'mat第{i+1}组')
                # matint[i,:, :] = np.round(matint[i,:, :]*(self.g_level-1)/(2**mblk[-1-i]-1))*(self.g_level-1)
                out1 = np.zeros((x.shape[0], mat.shape[1]))
                wj = 0 

                for j in range(n_xblk): 
                    #print(f'x第{j+1}组')
                    # xint[j ,:, :] = np.round(xint[j ,:, :]/(2**xblk[-1-j]-1) * (self.rdac-1))/(self.rdac-1)
                    if j==(n_xblk-1):   
                        out1 = out1 - self.process_matrix_matrix(xint[j ,:, :], matint[i,:, :]) *2**wj
                        # out1 = out1 - self.process_matrix_matrix1(xint[j ,:, :], matint[i,:, :], 2**xblk[-1-j]-1, 2**mblk[-1-i]-1) *2**wj
                        #print('3',out1)
                    else: 
                        out1 = out1 + self.process_matrix_matrix(xint[j ,:, :], matint[i,:, :]) *2**wj
                        # out1 = out1 + self.process_matrix_matrix1(xint[j ,:, :], matint[i,:, :], 2**xblk[-1-j]-1, 2**mblk[-1-i]-1) *2**wj
                        #print('4',out1)
                    wj += xblk[-1-j] 

                if i==(n_mblk-1):
                    out = out - out1*2**wi
                else:
                    out = out + out1*2**wi
                wi += mblk[-1-i]
            final_out = out*np.max(np.abs(x))*np.max(np.abs(mat))/(2**(xbits-1)-1)/(2**(mbits-1)-1)
            return final_out * self.csv_output_scaler


    def MapReduceDot(self, xin, matin, xblk=[1,1,2,4], mblk=[1,1,2,4], wire_factor=False):
        
        if len(xin.shape)==1: 
            x = xin.reshape((1, len(xin)))
        else:
            x = xin*1
            
        if len(matin.shape)==1: 
            mat = matin.reshape((1, len(matin))).T
        else:
            mat = matin*1
            
        n_row = x.shape[0]
        n_col = mat.shape[1]
        
        polish0 = mat.shape[0] % self.array_size[0] 
        polish1 = mat.shape[1] % self.array_size[1] 
        
        if polish1 != 0: 
            mat = np.hstack((mat, np.zeros((mat.shape[0], self.array_size[1] - polish1))))
             
        if polish0 != 0:
            mat = np.vstack((mat, np.zeros((self.array_size[0] - polish0, mat.shape[1]))))
            x = np.hstack((x, np.zeros((x.shape[0], self.array_size[0] - polish0))))
        
        result = np.zeros((x.shape[0], mat.shape[1])) 
        
        for i in range(int(mat.shape[1]/self.array_size[1])): 
            
            block_out_row = 0 
            
            for j in range(int(mat.shape[0]/self.array_size[0])): 

                operand_x = x[:, j*self.array_size[0] : (j+1)*self.array_size[0]]
                operand_m = mat[j*self.array_size[0] : (j+1)*self.array_size[0], i*self.array_size[1] : (i+1)*self.array_size[1]] 
                block_out_row += self.__dot(operand_x, operand_m, xblk, mblk, wire_factor) 
                
            result[:, i*self.array_size[1] : (i+1)*self.array_size[1]] = block_out_row 
            
        mid_result = result[:n_row, :n_col]
        
        if (len(xin.shape)==1) or (len(mat.shape)==1):
            final_result = mid_result.reshape(-1)
        else:
            final_result = mid_result
            
        return final_result  


# m=16
# # 测试电路模式
# pe_circuit = bitslicedpe(
#     mode='circuit',
#     HGS=1e-4, 
#     LGS=1e-5,
#     var=0.05, 
#     vnoise=0, 
#     wire_resistance=0,
#     array_size=(m,m),
#     rdac=256,
#     radc=1024,
#     vread=0.2,
#     g_level=2
# )
# 
# # 测试CSV模式
# pe_csv = bitslicedpe(
#     mode='csv',
#     N=m,  # 输入维度需要是4的倍数
#     array_size=(m,m),
#     D=2000, 
#     M=9000, 
#     Q=18000
# )
# 
# # 公共测试数据
# np.random.seed(26)
# x_test = np.random.randint(0, 1024, size=(m, m)).astype(np.int32)
# mat_test = np.random.uniform(low=-1.0, high=1.0, size=(m, m))
# 
# #print("\n新输入数据特征:")
# #print(f"x矩阵范围: [{x_test.min()}, {x_test.max()}] 类型: {x_test.dtype}")
# #print(f"mat矩阵范围: [{mat_test.min():.2f}, {mat_test.max():.2f}] 类型: {mat_test.dtype}")
# 
# #x_test = np.ones((32, 32))       # 4x4全1矩阵
# #mat_test = np.eye(32)           # 4x4单位矩阵
# 
# # 执行计算
# result_circuit = pe_circuit._bitslicedpe__dot(x_test, mat_test, xblk=[1,1,1,1,1,1,1,1], mblk=[1,1,1,1,1,1,1,1])
# result_csv = pe_csv._bitslicedpe__dot(x_test, mat_test, xblk=[1,1,1,1,1,1,1,1], mblk=[1,1,1,1,1,1,1,1])
# result = np.dot(x_test, mat_test)
# diff_circuit = np.abs(result_circuit - result)
# diff_csv = np.abs(result_csv - result)
# diff_matrix = np.abs(result_circuit - result_csv)
# # 结果比较
# print("电路模式输出:\n", result_circuit)
# print("\nCSV模式输出:\n", result_csv)
# print("\n电路模式差异绝对值:\n", diff_circuit)
# print("\nCSV模式差异绝对值:\n", diff_csv)
# print("\n矩阵差异绝对值:\n", diff_matrix)
# print(f"均值: {result_circuit.mean():.4f} 标准差: {result_circuit.std():.4f} 最大值: {result_circuit.max():.4f} 最小值: {result_circuit.min():.4f}")
# print(f"均值: {result_csv.mean():.4f} 标准差: {result_csv.std():.4f} 最大值: {result_csv.max():.4f} 最小值: {result_csv.min():.4f}")
# print(f"电路最大差异: {diff_circuit.max():.4f}")
# print(f"电路平均差异: {diff_circuit.mean():.4f}")
# print(f"csv最大差异: {diff_csv.max():.4f}")
# print(f"csv平均差异: {diff_csv.mean():.4f}")
# print(f"最大差异: {diff_matrix.max():.4f}")
# print(f"平均差异: {diff_matrix.mean():.4f}")