import os
import numpy as np
import tqdm
import matplotlib.pyplot as plt
from scipy.signal import spectrogram, windows
from scipy.interpolate import interp1d

# 导入spectrum模块中的函数（如果需要）
import importlib.util
spec = importlib.util.spec_from_file_location("spectrum", "/home/usrpb210/LimesdrDATA/spectrum(1).py")
spectrum_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spectrum_module)

def paper_style_analysis(data_path, sampling_rate=15e6, Tw=0.1, step=0.02, color_range=None, freq_range=[-600, 600], window_type='blackman', correlation_type='rx1_rx2'):
    """
    按照论文逻辑修改：Tw=0.1s 的相干集成 [cite: 96]
    核心改进：
    1. 消除伪影：长窗口（0.1s）包含多个协议周期，平滑掉发射信号包络波动
    2. 处理增益：对1.5M点做FFT，带来约61dB的信噪比提升
    3. 对齐论文定义：直接提取完整的微多普勒分布
    
    参数:
        data_path: 数据路径
        sampling_rate: 采样率，默认15e6 Hz
        Tw: 窗口时间长度（秒），默认0.1s [cite: 96]
        step: 窗口步长（秒），默认0.02s
        color_range: 颜色范围 [vmin, vmax]，默认None（自适应）
        freq_range: 频率范围 [min_freq, max_freq]，默认[-600, 600] Hz
    """
    tx_folder = os.path.join(data_path, "Channel0")
    rx_folder = os.path.join(data_path, "Channel1")
    
    # 根据correlation_type决定使用哪些通道
    if correlation_type == 'tx_tx':
        # Tx-Tx自相关：使用Channel0（Tx）
        if not os.path.exists(tx_folder):
            raise ValueError(f"数据路径不存在: {tx_folder}")
        use_rx2 = False
        use_channel = 'Channel0'
    elif correlation_type == 'rx1_rx1':
        # Rx1-Rx1自相关：使用Channel1（Rx）
        if not os.path.exists(rx_folder):
            raise ValueError(f"数据路径不存在: {rx_folder}")
        use_rx2 = False
        use_channel = 'Channel1'
    else:
        # Rx1-Rx2互相关：使用Channel0和Channel1
        if not os.path.exists(tx_folder) or not os.path.exists(rx_folder):
            raise ValueError(f"数据路径不存在: {tx_folder} 或 {rx_folder}")
        use_rx2 = True
        use_channel = None
    
    # 1. 按照文件名排序，直接加载所有信号（不进行 process_files 筛选）
    # 使用数字排序：提取 center 和 frame 的数字部分进行排序
    def extract_sort_key(filepath):
        """提取文件名中的 center 和 frame 数字用于排序"""
        filename = os.path.basename(filepath)
        try:
            # 提取 center 后面的数字
            center_part = filename.split("center")[1].split("frame")[0]
            # 提取 frame 后面的数字
            frame_part = filename.split("frame")[1].split(".bin")[0]
            return (int(center_part), int(frame_part))
        except (IndexError, ValueError):
            # 如果解析失败，返回文件名本身（字符串排序）
            return (0, filename)
    
    # 根据correlation_type选择要使用的文件夹
    if use_channel == 'Channel1':
        # 使用Channel1做自相关
        source_folder = rx_folder
        source_files = sorted(
            [os.path.join(source_folder, f) for f in os.listdir(source_folder) if f.endswith('.bin')],
            key=extract_sort_key
        )
        tx_files = source_files
    else:
        # 使用Channel0
        tx_files = sorted(
            [os.path.join(tx_folder, f) for f in os.listdir(tx_folder) if f.endswith('.bin')],
            key=extract_sort_key
        )
    
    if use_rx2:
        rx_files = sorted(
            [os.path.join(rx_folder, f) for f in os.listdir(rx_folder) if f.endswith('.bin')],
            key=extract_sort_key
        )
    
    # 打印前几个文件名用于验证排序
    print(f"\n文件排序验证（前10个文件）:")
    for i, f in enumerate(tx_files[:10]):
        print(f"  {i}: {os.path.basename(f)}")
    
    if len(tx_files) == 0 or (use_rx2 and len(rx_files) == 0):
        raise ValueError(f"未找到 .bin 文件")
    
    total_files = len(tx_files) if not use_rx2 else min(len(tx_files), len(rx_files))
    
    # 2. 拼接所有数据（周期性增强能量：每10帧一个周期，第10帧增强2倍）
    period = 10  # 10帧一个周期
    amplification = 2.0  # 放大倍数（第10帧）
    print(f"\n周期性增强设置: 每 {period} 个frame一个周期，第10帧放大 {amplification} 倍")
    
    if correlation_type == 'tx_tx':
        print(f"正在拼接 {total_files} 个文件（Tx-Tx self-correlation, Channel0）...")
        all_tx = []
        amplified_count = 0
        for i in tqdm.tqdm(range(total_files), desc="加载文件"):
            tx_data = np.fromfile(tx_files[i], dtype=np.int16).astype(np.float32).view(np.complex64)
            # 每10帧一个周期：第10帧（索引9, 19, 29...）增强2倍
            if (i + 1) % period == 0:
                tx_data = tx_data * amplification
                amplified_count += 1
                if amplified_count <= 5:  # 只打印前5个
                    print(f"  第 {i+1} 帧 (索引{i}): 能量增强 {amplification} 倍")
            all_tx.append(tx_data)
        print(f"  总共增强了 {amplified_count} 个frame")
        full_tx = np.concatenate(all_tx)
        full_rx1 = full_tx
        full_rx2 = None
    elif correlation_type == 'rx1_rx1':
        print(f"正在拼接 {total_files} 个文件（Rx1-Rx1 self-correlation, Channel1）...")
        all_rx = []
        amplified_count = 0
        for i in tqdm.tqdm(range(total_files), desc="加载文件"):
            rx_data = np.fromfile(tx_files[i], dtype=np.int16).astype(np.float32).view(np.complex64)
            # 每10帧一个周期：第10帧（索引9, 19, 29...）增强2倍
            if (i + 1) % period == 0:
                rx_data = rx_data * amplification
                amplified_count += 1
                if amplified_count <= 5:  # 只打印前5个
                    print(f"  第 {i+1} 帧 (索引{i}): 能量增强 {amplification} 倍")
            all_rx.append(rx_data)
        print(f"  总共增强了 {amplified_count} 个frame")
        full_rx = np.concatenate(all_rx)
        full_rx1 = full_rx
        full_rx2 = None
    else:
        print(f"正在拼接 {total_files} 个文件（Rx1-Rx2 cross-correlation）...")
        all_rx1 = []
        all_rx2 = []
        amplified_count = 0
        for i in tqdm.tqdm(range(total_files), desc="加载文件"):
            rx1_data = np.fromfile(tx_files[i], dtype=np.int16).astype(np.float32).view(np.complex64)
            rx2_data = np.fromfile(rx_files[i], dtype=np.int16).astype(np.float32).view(np.complex64)
            # 每10帧一个周期：第10帧（索引9, 19, 29...）增强2倍
            if (i + 1) % period == 0:
                rx1_data = rx1_data * amplification
                rx2_data = rx2_data * amplification
                amplified_count += 1
                if amplified_count <= 5:  # 只打印前5个
                    print(f"  第 {i+1} 帧 (索引{i}): 能量增强 {amplification} 倍")
            all_rx1.append(rx1_data)
            all_rx2.append(rx2_data)
        print(f"  总共增强了 {amplified_count} 个frame")
        full_rx1 = np.concatenate(all_rx1)
        full_rx2 = np.concatenate(all_rx2)
        # 确保两个信号长度一致
        min_len = min(len(full_rx1), len(full_rx2))
        full_rx1 = full_rx1[:min_len]
        full_rx2 = full_rx2[:min_len]
    
    print(f"原始信号总长度: {len(full_rx1)} 采样点 ({len(full_rx1)/sampling_rate:.2f} 秒)")
    
    # 2.5. 降采样到1/16以降低计算量
    print("\n降采样到1/16以降低计算量...")
    full_rx1 = full_rx1[::16]  # 每16个点取1个
    if full_rx2 is not None:
        full_rx2 = full_rx2[::16]  # 每16个点取1个
    effective_sampling_rate = sampling_rate / 16  # 有效采样率变为1/16
    
    print(f"降采样后信号长度: {len(full_rx1)} 采样点 ({len(full_rx1)/effective_sampling_rate:.2f} 秒)")
    print(f"有效采样率: {effective_sampling_rate/1e6:.2f} MHz")
    
    # 3. 计算点对点乘积流
    if correlation_type == 'tx_tx':
        # Tx-Tx自相关：y_tx * conj(y_tx) (Channel0)
        print("\n计算乘积流 (y_tx * conj(y_tx)) - Tx-Tx self-correlation (Channel0)...")
        prod_stream = full_rx1 * np.conj(full_rx1)
    elif correlation_type == 'rx1_rx1':
        # Rx1-Rx1自相关：y_rx1 * conj(y_rx1) (Channel1)
        print("\n计算乘积流 (y_rx1 * conj(y_rx1)) - Rx1-Rx1 self-correlation (Channel1)...")
        prod_stream = full_rx1 * np.conj(full_rx1)
    else:
        # Rx1-Rx2互相关：conj(y_rx1) * y_rx2
        print("\n计算乘积流 (conj(y_rx1) * y_rx2) - Rx1-Rx2 cross-correlation...")
        prod_stream = np.conj(full_rx1) * full_rx2
    
    # 4. 论文参数 [cite: 164] - 使用降采样后的有效采样率
    nperseg = int(effective_sampling_rate * Tw)  # 窗口长度（降采样后）
    noverlap = int(effective_sampling_rate * (Tw - step))  # 重叠长度
    
    print(f"\n论文参数设置（降采样后）:")
    print(f"  - 窗口时间 Tw: {Tw}s")
    print(f"  - 窗口长度: {nperseg} 采样点")
    print(f"  - 步长: {step}s ({int(effective_sampling_rate * step)} 采样点)")
    print(f"  - 重叠: {noverlap} 采样点")
    print(f"  - 处理增益: ~{10*np.log10(nperseg):.1f} dB")
    
    # 5. 执行长窗口 FFT (对应公式 5 的积分) [cite: 129]
    # 使用窗口函数来抑制伪影
    # 选项：'blackman' (更好的旁瓣抑制), 'boxcar'/'rectangular' (方窗), 'hann', 'hamming', 'kaiser'
    print(f"\n执行长集成处理 (窗口: {Tw}s)...")
    
    if window_type.lower() == 'blackman':
        win = windows.blackman(nperseg)
        print(f"  使用窗口: Blackman (更好的旁瓣抑制)")
    elif window_type.lower() in ['boxcar', 'rectangular', 'rect', '方窗']:
        win = windows.boxcar(nperseg)  # 方窗（矩形窗）
        print(f"  使用窗口: Boxcar/Rectangular (方窗)")
    elif window_type.lower() == 'hann':
        win = windows.hann(nperseg)
        print(f"  使用窗口: Hann")
    elif window_type.lower() == 'hamming':
        win = windows.hamming(nperseg)
        print(f"  使用窗口: Hamming")
    elif window_type.lower() == 'kaiser':
        win = windows.kaiser(nperseg, beta=8)
        print(f"  使用窗口: Kaiser (beta=8)")
    else:
        win = windows.blackman(nperseg)  # 默认使用 Blackman
        print(f"  未知窗口类型 '{window_type}'，使用默认: Blackman")
    
    f, t, Sxx = spectrogram(
        prod_stream, 
        fs=effective_sampling_rate,  # 使用降采样后的采样率
        window=win, 
        nperseg=nperseg, 
        noverlap=noverlap, 
        return_onesided=False
    )
    # 注意：对于复数输入，spectrogram会自动返回复数结果
    
    # 6. 结果处理
    f = np.fft.fftshift(f)  # 将频率轴移到中心
    Sxx = np.fft.fftshift(Sxx, axes=0)  # 将频谱移到中心
    Sxx_db = 10 * np.log10(np.abs(Sxx) + 1e-10)  # 转换为dB
    
    # 7. 时间轴和频率轴校准（采样时间校准问题）
    # 根据数据文件夹自动判断是否需要1.7倍拉伸
    # 3_Walking_far_diff_before 使用USB2，数据慢了1.7倍，需要拉伸
    # 20251216walknon 不需要拉伸
    if '3_Walking_far_diff_before' in data_path:
        time_stretch_factor = 1.7
        stretch_enabled = True
        print(f"\n检测到数据文件夹包含 '3_Walking_far_diff_before'")
        print(f"应用1.7倍时间轴拉伸和频率轴压缩（USB2数据校准）")
    elif '20251216walknon' in data_path:
        time_stretch_factor = 1.0
        stretch_enabled = False
        print(f"\n检测到数据文件夹包含 '20251216walknon'")
        print(f"不应用时间轴拉伸")
    else:
        # 默认不拉伸，但可以手动指定
        time_stretch_factor = 1.0
        stretch_enabled = False
        print(f"\n未识别的数据文件夹，默认不应用时间轴拉伸")
    
    # 频率轴处理：如果启用拉伸，频率轴应该真正除以time_stretch_factor（缩短）
    # 时间轴：乘以1.7（拉伸）✓
    # 频率轴：除以1.7（缩短）- 需要真正除以，而不是先扩大再压缩
    min_freq_display, max_freq_display = freq_range
    
    if stretch_enabled:
        # 方法：先将频率轴除以1.7，然后裁剪到显示范围
        # 这样频率轴的值真正缩小了1.7倍
        f_divided = f / time_stretch_factor  # 频率轴除以1.7
        
        print(f"原始频率轴范围: [{f[0]:.1f}, {f[-1]:.1f}] Hz")
        print(f"除以{time_stretch_factor}后频率轴范围: [{f_divided[0]:.1f}, {f_divided[-1]:.1f}] Hz")
        
        # 裁剪到显示范围
        mask_calc = (f_divided >= min_freq_display) & (f_divided <= max_freq_display)
        f_display = f_divided[mask_calc]
        Sxx_db_filtered = Sxx_db[mask_calc, :]
        
        print(f"显示频率范围（除以{time_stretch_factor}后）: [{f_display[0]:.1f}, {f_display[-1]:.1f}] Hz")
        print(f"频率轴已除以{time_stretch_factor}（缩短{time_stretch_factor}倍）")
    else:
        # 不拉伸，直接使用原始频率轴
        print(f"计算频率范围: [{min_freq_display:.1f}, {max_freq_display:.1f}] Hz")
        print(f"显示频率范围: [{min_freq_display}, {max_freq_display}] Hz")
        
        mask_calc = (f >= min_freq_display) & (f <= max_freq_display)
        f_display = f[mask_calc]
        Sxx_db_filtered = Sxx_db[mask_calc, :]
    
    # 时间轴拉伸（如果启用）
    t_stretched = t * time_stretch_factor
    
    f_filtered = f_display
    
    print(f"频谱图尺寸: {Sxx_db_filtered.shape} (频率 × 时间)")
    if stretch_enabled:
        print(f"时间范围（拉伸{time_stretch_factor}倍后）: [{t_stretched[0]:.2f}, {t_stretched[-1]:.2f}] 秒")
    else:
        print(f"时间范围: [{t_stretched[0]:.2f}, {t_stretched[-1]:.2f}] 秒")
    
    # 8. 自适应颜色范围
    if color_range is None:
        vmin_val = np.percentile(Sxx_db_filtered, 5)  # 5%分位数
        vmax_val = np.percentile(Sxx_db_filtered, 95)  # 95%分位数
        color_range = [vmin_val, vmax_val]
        print(f"自适应颜色范围: [{vmin_val:.1f}, {vmax_val:.1f}] dB")
    else:
        vmin_val, vmax_val = color_range
        print(f"使用指定颜色范围: [{vmin_val}, {vmax_val}]")
    
    # 9. 绘图
    print("\n生成多普勒-时间谱图...")
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 字体大小设置（论文用）
    tick_size = 18
    cbar_label_size = 18
    axis_label_size = 18
    
    mesh = ax.pcolormesh(
        t_stretched,  # 使用拉伸后的时间轴
        f_filtered,   # 使用压缩后的频率轴
        Sxx_db_filtered, 
        shading='auto', 
        cmap='jet', 
        vmin=vmin_val, 
        vmax=vmax_val
    )
    
    ax.tick_params(axis='x', labelsize=tick_size)
    ax.tick_params(axis='y', labelsize=tick_size)
    
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label('Relative Power (dB)', fontsize=cbar_label_size)
    cbar.ax.tick_params(labelsize=tick_size)
    # colorbar的范围会自动使用pcolormesh中设置的vmin和vmax
    
    ax.set_xlabel('Time (s)', fontsize=axis_label_size)
    ax.set_ylabel('Doppler Frequency (Hz)', fontsize=axis_label_size)
    # 标题已移除（用于论文）
    ax.grid(True)
    
    # 设置频率轴刻度（使用显示范围）
    if freq_range is not None:
        min_freq_display, max_freq_display = freq_range
        current_yticks = list(ax.get_yticks())
        desired_yticks = set(current_yticks + [min_freq_display, max_freq_display])
        y_min_lim, y_max_lim = ax.get_ylim()
        final_yticks = sorted([tick for tick in desired_yticks if y_min_lim <= tick <= y_max_lim])
        ax.set_yticks(final_yticks)
    
    fig.tight_layout(pad=0.5)
    
    # 10. 保存图片
    save_dir = 'picture/doppler/'
    os.makedirs(save_dir, exist_ok=True)
    # 根据窗口类型和correlation类型生成文件名
    window_suffix = window_type.lower() if window_type.lower() not in ['rectangular', 'rect', '方窗'] else 'boxcar'
    if correlation_type == 'tx_tx':
        save_filename = f"CAF_Tx_Tx_autocorrelation_Channel0_{window_suffix}.png"
        completion_msg = "✅ Tx-Tx CAF分析完成! (Channel0)"
    elif correlation_type == 'rx1_rx1':
        save_filename = f"CAF_Rx1_Rx1_autocorrelation_Channel1_{window_suffix}.png"
        completion_msg = "✅ Rx1-Rx1 CAF分析完成! (Channel1)"
    else:
        save_filename = f"CAF_Rx1_Rx2_crosscorrelation_{window_suffix}.png"
        completion_msg = "✅ Rx1-Rx2 CAF分析完成!"
    save_path = os.path.join(save_dir, save_filename)
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.02)
    print(f"\n谱图已保存至: {save_path}")
    
    plt.show()
    plt.close(fig)
    
    print(f"\n{completion_msg}")
    return f_filtered, t, Sxx_db_filtered

# 运行测试
if __name__ == "__main__":
    # 使用论文风格的长窗口FFT方法
    # 可以切换窗口类型：'blackman', 'boxcar'/'rectangular' (方窗), 'hann', 'hamming', 'kaiser'
    
    # 运行 Tx-Tx 自相关 - 3_Walking_far_diff_before
    print("=" * 60)
    print("=" * 60)
    # paper_style_analysis(
    #     './data/20251216walknon/',
    #     sampling_rate=15e6,
    #     Tw=0.3,
    #     step=0.02,
    #     color_range=[20, 60],  # 锁定颜色范围
    #     freq_range=[-500, 500],  # 频率范围 -2000 到 2000 Hz
    #     window_type='blackman',
    #     correlation_type='rx1_rx1'  # rx1_rx1
    # )
    
    # # 第二个文件夹：20251216walknon (正常数据，不应用拉伸)
    # paper_style_analysis(
    #     './data/20251216walknon/',
    #     sampling_rate=15e6,
    #     Tw=0.3,
    #     step=0.02,
    #     color_range=[20, 60],  # 锁定颜色范围
    #     freq_range=[-500, 500],  # 频率范围 -2000 到 2000 Hz
    #     window_type='blackman',
    #     correlation_type='tx_tx'  # tx-tx自相关
    # )
    paper_style_analysis(
        './data/20251216walknon/',
        sampling_rate=15e6,
        Tw=0.3,
        step=0.02,
        color_range=[40, 70],  # 锁定颜色范围（下限40，上限70）
        freq_range=[-500, 500],  # 频率范围 -2000 到 2000 Hz
        window_type='blackman',
        correlation_type=''  # Tx-Rx1自相关
    )
    
    # # 再运行方窗（矩形窗）
    # print("\n" + "=" * 60)
    # print("运行 Boxcar/Rectangular 窗（方窗）版本")
    # print("=" * 60)
    # paper_style_analysis(
    #     './20251216walknon/',
    #     sampling_rate=15e6,
    #     Tw=0.2,
    #     step=0.05,
    #     color_range=None,
    #     freq_range=[-1200, 1200],
    #     window_type='boxcar'  # 方窗
    # )