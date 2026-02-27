# -*- coding: utf-8 -*-
import torch
from typing import Tuple, Dict, Union, List
from memintelli.pimpy.memmat_tensor import DPETensor

class CIM_FFT_Config:
    """
    CIM MRFFT 仿真项目的统一接口管理类 (控制中心)。
    将生涩的底层电导参数封装为直观的物理器件阻值和阵列参数，并统一管理算法参数。
    """

    def __init__(
        self,
        # ================= 物理器件与阵列参数 =================
        HRS: float = 1e5,                        # 高阻态阻值 (High Resistance State), 单位: 欧姆 (Ω)
        LRS: float = 1e3,                        # 低阻态阻值 (Low Resistance State), 单位: 欧姆 (Ω)
        g_level: int = 16,                       # 器件支持的电导阶数 (例如 16 对应 4-bit)
        write_variation: float = 0.02,           # 编程 (Set/Reset) 后的阻值波动
        read_variation: Union[float, Dict[int, float]] = 0.02, # 读操作时的电导波动
        vnoise: float = 0.05,                    # 系统电压噪声
        adc_precision: Union[int, List[int], Tuple[int, ...]] = 8, # ADC 精度位数 (Bits)
        dac_precision: int = 4,                  # DAC 精度位数 (Bits)
        rate_stuck_on: float = 0.001,            # 阵列中器件 Stuck-ON (卡在低阻态/高电导) 的损坏率
        rate_stuck_off: float = 0.000,           # 阵列中器件 Stuck-OFF (卡在高阻态/低电导) 的损坏率
        
        # ================= MRFFT 算法参数 =================
        N: int = 1024,                           # FFT 的总点数
        radix_a: int = 32,                       # 分解基数 a (例如 N = a * b)
        radix_b: int = 32,                       # 分解基数 b
        paral_size: Tuple[int, int] = (64, 64),  # 分块矩阵 (Crossbar) 的并行计算尺寸
        quant_gran: Tuple[int, int] = (64, 64),  # 量化粒度
        
        # ================= 仿真运行参数 =================
        input_folder: str = 'liver_slices',      # 测试图像文件夹
        device_name: str = 'cpu',                # 运行设备 ('cpu' 或 'cuda')
        xblk: List[int] = None,                  # xblk 参数
        mblk: List[int] = None,                  # mblk 参数
        ablk: List[int] = None                   # ablk 参数
    ):
        """
        初始化配置类，参数对应关系说明：

        【物理参数】
        - HRS (高阻态): 器件复位 (Reset) 后的高电阻值。内部会转化为低电导状态 (LGS = 1 / HRS)。
        - LRS (低阻态): 器件置位 (Set) 后的低电阻值。内部会转化为高电导状态 (HGS = 1 / LRS)。
          * 这两者决定了阵列的开关比 (ON/OFF Ratio = HRS / LRS)。
        - g_level: 器件可编程的电导状态数量。如果 g_level=16，即相当于 4-bit 权重表示能力。
        - write_variation: 写入 (编程) 过程中产生的阻抗涨落，一般以相对标准差的形式给出。
        - read_variation: 读操作时的动态噪声 (电导的读出波动)，可以是全局一致的浮点数，也可以针对不同电导阶数设置字典。
        - vnoise: 系统级读电压的随机高斯噪声波动大小。
        - adc_precision / dac_precision: 模数转换器和数模转换器的比特精度，内部转化为离散的分辨率层级 (radc=2^adc_precision, rdac=2^dac_precision)。
        - rate_stuck_on: 器件损坏并卡在低阻态 (HGS) 的概率。
        - rate_stuck_off: 器件损坏并卡在高阻态 (LGS) 的概率。

        【算法参数】
        - N: MRFFT 算法的总计算点数。
        - radix_a / radix_b: MRFFT 中的二维化分解基数。
        - paral_size: 表示将矩阵拆分为多大尺寸的子交叉阵列 (Crossbar Array) 进行并行计算。
        - quant_gran: 表示权重的量化粒度大小。
        """
        self.HRS = float(HRS)
        self.LRS = float(LRS)
        self.g_level = int(g_level)
        self.write_variation = float(write_variation)
        self.read_variation = read_variation
        self.vnoise = float(vnoise)
        self.adc_precision = adc_precision
        self.dac_precision = int(dac_precision)
        self.rate_stuck_on = float(rate_stuck_on)
        self.rate_stuck_off = float(rate_stuck_off)

        self.N = int(N)
        self.radix_a = int(radix_a)
        self.radix_b = int(radix_b)
        self.paral_size = tuple(paral_size)
        self.quant_gran = tuple(quant_gran)
        
        self.input_folder = str(input_folder)
        self.device_name = str(device_name)
        self.xblk = xblk if xblk is not None else [1] * 12
        self.mblk = mblk if mblk is not None else [1] * 8
        self.ablk = ablk if ablk is not None else [1] * 12

    @property
    def on_off_ratio(self) -> float:
        """计算器件的开关比 (ON/OFF Ratio = HRS / LRS)"""
        return self.HRS / self.LRS

    @property
    def HGS(self) -> float:
        """返回 MemIntelli 引擎所需的 高电导状态 (High Conductance State)，对应低阻态"""
        return 1.0 / self.LRS

    @property
    def LGS(self) -> float:
        """返回 MemIntelli 引擎所需的 低电导状态 (Low Conductance State)，对应高阻态"""
        return 1.0 / self.HRS

    @property
    def radc(self) -> Union[int, List[int]]:
        """将 ADC 位数精度转化为离散分辨率 (2^bits)"""
        if isinstance(self.adc_precision, (list, tuple)):
            return [2 ** b for b in self.adc_precision]
        return 2 ** self.adc_precision

    @property
    def rdac(self) -> int:
        """将 DAC 位数精度转化为离散分辨率 (2^bits)"""
        return 2 ** self.dac_precision

    def build_mem_engine(self, device: torch.device) -> DPETensor:
        """
        根据物理参数一键实例化配置好的 MemIntelli DPETensor 引擎。
        
        Args:
            device (torch.device): PyTorch 运行的硬件设备 (如 torch.device('cuda:0') 或 torch.device('cpu'))
            
        Returns:
            DPETensor: 实例化且配置完成的存内计算引擎
        """
        engine = DPETensor(
            HGS=self.HGS,
            LGS=self.LGS,
            g_level=self.g_level,
            write_variation=self.write_variation,
            read_variation=self.read_variation,
            vnoise=self.vnoise,
            rdac=self.rdac,
            radc=self.radc,
            rate_stuck_HGS=self.rate_stuck_on,   # Stuck-ON 对应卡在低阻态/高电导态 (HGS)
            rate_stuck_LGS=self.rate_stuck_off,  # Stuck-OFF 对应卡在高阻态/低电导态 (LGS)
            device=device
        )
        return engine

    def __repr__(self) -> str:
        return (f"<CIM_FFT_Config | N={self.N}, "
                f"ON/OFF Ratio={self.on_off_ratio:.1f}, "
                f"ADC/DAC={self.adc_precision}/{self.dac_precision}-bit>")


# ================= 全局配置实例 =================
# 用户可以直接在这里修改所有参数
current_config = CIM_FFT_Config(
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
    rate_stuck_off=0.0,
    
    # 仿真运行相关参数
    input_folder='liver_slices',
    device_name='cpu',
    xblk=[1 for _ in range(12)],
    mblk=[1 for _ in range(8)],
    ablk=[1 for _ in range(12)]
)

if __name__ == '__main__':
    import multiprocessing
    from core_mrfft_acim import run_simulation
    
    # 兼容 Windows 系统的多进程安全运行
    multiprocessing.freeze_support()
    
    print(">>> 启动仿真，使用的配置参数如下:")
    print(current_config)
    
    # 执行仿真
    run_simulation(current_config)
