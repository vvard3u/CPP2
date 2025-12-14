import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Чтение данных
cpu_naive_data = pd.read_csv('naive_results.csv')
cpu_vectorized_data = pd.read_csv('vectorized_results.csv')
cuda_naive_data = pd.read_csv('cuda_naive_results.csv')
cuda_optimized_data = pd.read_csv('cuda_optimized_results.csv')

# Создание общей фигуры для всех графиков (2 строки, 2 столбца)
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# График времени выполнения
ax1 = axes[0, 0]
ax1.plot(cpu_naive_data['Size'], cpu_naive_data['Time_ms'], label='CPU Naive', marker='o', linewidth=2)
ax1.plot(cpu_vectorized_data['Size'], cpu_vectorized_data['Time_ms'], label='CPU Vectorized', marker='s', linewidth=2)
ax1.plot(cuda_naive_data['Size'], cuda_naive_data['Time_ms'], label='CUDA Naive', marker='^', linewidth=2)
ax1.plot(cuda_optimized_data['Size'], cuda_optimized_data['Time_ms'], label='CUDA Optimized', marker='d', linewidth=2)
ax1.set_title('Время выполнения vs Размер матрицы', fontsize=12, fontweight='bold')
ax1.set_xlabel('Размер матрицы (N×N)', fontsize=10)
ax1.set_ylabel('Время (мс)', fontsize=10)
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)
ax1.set_yscale('log')
ax1.tick_params(axis='both', which='major', labelsize=9)

# График GFLOPS
ax2 = axes[0, 1]
ax2.plot(cpu_naive_data['Size'], cpu_naive_data['GFLOPS'], label='CPU Naive', marker='o', linewidth=2)
ax2.plot(cpu_vectorized_data['Size'], cpu_vectorized_data['GFLOPS'], label='CPU Vectorized', marker='s', linewidth=2)
ax2.plot(cuda_naive_data['Size'], cuda_naive_data['GFLOPS'], label='CUDA Naive', marker='^', linewidth=2)
ax2.plot(cuda_optimized_data['Size'], cuda_optimized_data['GFLOPS'], label='CUDA Optimized', marker='d', linewidth=2)
ax2.set_title('Производительность (GFLOPS) vs Размер матрицы', fontsize=12, fontweight='bold')
ax2.set_xlabel('Размер матрицы (N×N)', fontsize=10)
ax2.set_ylabel('GFLOPS', fontsize=10)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
ax2.tick_params(axis='both', which='major', labelsize=9)

# График MB/s
ax3 = axes[1, 0]
ax3.plot(cpu_naive_data['Size'], cpu_naive_data['MBps'], label='CPU Naive', marker='o', linewidth=2)
ax3.plot(cpu_vectorized_data['Size'], cpu_vectorized_data['MBps'], label='CPU Vectorized', marker='s', linewidth=2)
ax3.plot(cuda_naive_data['Size'], cuda_naive_data['MBps'], label='CUDA Naive', marker='^', linewidth=2)
ax3.plot(cuda_optimized_data['Size'], cuda_optimized_data['MBps'], label='CUDA Optimized', marker='d', linewidth=2)
ax3.set_title('Пропускная способность (MB/s) vs Размер матрицы', fontsize=12, fontweight='bold')
ax3.set_xlabel('Размер матрицы (N×N)', fontsize=10)
ax3.set_ylabel('MB/s', fontsize=10)
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3)
ax3.tick_params(axis='both', which='major', labelsize=9)

# График ускорения относительно CPU Naive
ax4 = axes[1, 1]

# Функция для интерполяции и выравнивания размеров
def align_speeds(base_data, comp_data, sizes):
    base_times = np.interp(sizes, base_data['Size'], base_data['Time_ms'])
    comp_times = np.interp(sizes, comp_data['Size'], comp_data['Time_ms'])
    return base_times / comp_times

# Определяем общий диапазон размеров
all_sizes = np.unique(np.concatenate([
    cpu_naive_data['Size'].values,
    cpu_vectorized_data['Size'].values,
    cuda_naive_data['Size'].values,
    cuda_optimized_data['Size'].values
]))

# Вычисляем ускорение для каждого метода относительно CPU Naive
vectorized_speedup = align_speeds(cpu_naive_data, cpu_vectorized_data, all_sizes)
cuda_naive_speedup = align_speeds(cpu_naive_data, cuda_naive_data, all_sizes)
cuda_optimized_speedup = align_speeds(cpu_naive_data, cuda_optimized_data, all_sizes)

ax4.plot(all_sizes, np.ones_like(all_sizes), label='CPU Naive (baseline)', linestyle='--', linewidth=1)
ax4.plot(all_sizes, vectorized_speedup, label='CPU Vectorized', marker='s', linewidth=2)
ax4.plot(all_sizes, cuda_naive_speedup, label='CUDA Naive', marker='^', linewidth=2)
ax4.plot(all_sizes, cuda_optimized_speedup, label='CUDA Optimized', marker='d', linewidth=2)
ax4.set_title('Ускорение относительно CPU Naive', fontsize=12, fontweight='bold')
ax4.set_xlabel('Размер матрицы (N×N)', fontsize=10)
ax4.set_ylabel('Ускорение (раз)', fontsize=10)
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3)
ax4.set_yscale('log')
ax4.tick_params(axis='both', which='major', labelsize=9)

plt.tight_layout()
plt.savefig('all_comparisons.png', dpi=150, bbox_inches='tight')
plt.close()

# Сохраняем отдельные графики для сравнения
figures_to_save = [
    ('Время выполнения', 'time_comparison.png', 'Time_ms'),
    ('GFLOPS', 'gflops_comparison.png', 'GFLOPS'),
    ('MB/s', 'mbps_comparison.png', 'MBps')
]

for title, filename, column in figures_to_save:
    plt.figure(figsize=(10, 6))
    plt.plot(cpu_naive_data['Size'], cpu_naive_data[column], label='CPU Naive', marker='o', linewidth=2)
    plt.plot(cpu_vectorized_data['Size'], cpu_vectorized_data[column], label='CPU Vectorized', marker='s', linewidth=2)
    plt.plot(cuda_naive_data['Size'], cuda_naive_data[column], label='CUDA Naive', marker='^', linewidth=2)
    plt.plot(cuda_optimized_data['Size'], cuda_optimized_data[column], label='CUDA Optimized', marker='d', linewidth=2)
    plt.title(f'{title} vs Размер матрицы', fontsize=12, fontweight='bold')
    plt.xlabel('Размер матрицы (N×N)', fontsize=10)
    plt.ylabel(title, fontsize=10)
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    if column == 'Time_ms':
        plt.yscale('log')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

print("Визуализации сохранены:")
print("- all_comparisons.png (все графики на одной фигуре)")
print("- time_comparison.png (график времени выполнения)")
print("- gflops_comparison.png (график GFLOPS)")
print("- mbps_comparison.png (график MB/s)")