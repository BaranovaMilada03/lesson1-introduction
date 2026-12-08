import time
import torch

def create_test_data():
    """Генерация матриц заданных размеров на CPU (Задание 3.1)"""
    matrix_sizes = [
        (64, 1024, 1024),
        (128, 512, 512),
        (256, 256, 256)
    ]
    
    torch.manual_seed(42)
    data_dict = {}
    
    for size in matrix_sizes:
        # Простая проверка корректности размерностей
        if len(size) != 3 or any(d <= 0 for d in size):
            raise ValueError(f"Размерность {size} должна состоять из 3 положительных чисел")
            
        tensor_x = torch.randn(size, dtype=torch.float32)
        tensor_y = torch.randn(size, dtype=torch.float32)
        data_dict[size] = (tensor_x, tensor_y)
        
    return data_dict


def get_execution_time(operation, use_cuda=False, warmup_runs=3, total_runs=10):
    """Измерение среднего времени выполнения операции в мс (Задание 3.2)"""
    if total_runs <= 0:
        raise ValueError("Количество повторений должно быть больше нуля")

    # Предварительный прогрев
    for _ in range(warmup_runs):
        operation()

    if use_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA недоступна")
        torch.cuda.synchronize()
        
        # Используем CUDA события для точного замера на GPU
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)

        start_ev.record()
        for _ in range(total_runs):
            operation()
        end_ev.record()

        torch.cuda.synchronize()
        return float(start_ev.elapsed_time(end_ev) / total_runs)

    # Замер на CPU
    t_start = time.time()
    for _ in range(total_runs):
        operation()
    t_end = time.time()
    
    return float(((t_end - t_start) * 1000.0) / total_runs)


def run_benchmarks():
    """Тестирование производительности и вывод результатов (Задание 3.3)"""
    has_cuda = torch.cuda.is_available()
    
    if has_cuda:
        print(f"Запуск на видеокарте: {torch.cuda.get_device_name(0)}\n")
    else:
        print("Видеокарта с поддержкой CUDA не найдена. Тесты пройдут только на CPU.\n")

    all_matrices = create_test_data()

    for dims, (x_cpu, y_cpu) in all_matrices.items():
        print(f"=== Анализ размерности: {dims[0]}x{dims[1]}x{dims[2]} ===")
        print("Операция                 | CPU (мс)   | GPU (мс)   | Ускорение")
        print("-" * 65)

        # Перенос на GPU при наличии
        x_gpu = x_cpu.cuda() if has_cuda else None
        y_gpu = y_cpu.cuda() if has_cuda else None

        # Описываем бенчмарки через функции для CPU и GPU
        bench_ops = {
            "Матричное умножение": {
                "cpu": lambda: torch.matmul(x_cpu, y_cpu),
                "gpu": lambda: torch.matmul(x_gpu, y_gpu) if has_cuda else None
            },
            "Поэлементное сложение": {
                "cpu": lambda: x_cpu + y_cpu,
                "gpu": lambda: x_gpu + y_gpu if has_cuda else None
            },
            "Поэлементное умножение": {
                "cpu": lambda: x_cpu * y_cpu,
                "gpu": lambda: x_gpu * y_gpu if has_cuda else None
            },
            "Транспонирование": {
                "cpu": lambda: x_cpu.transpose(1, 2).contiguous(),
                "gpu": lambda: x_gpu.transpose(1, 2).contiguous() if has_cuda else None
            },
            "Сумма всех элементов": {
                "cpu": lambda: torch.sum(x_cpu),
                "gpu": lambda: torch.sum(x_gpu) if has_cuda else None
            }
        }

        for name, kernels in bench_ops.items():
            cpu_time = get_execution_time(kernels["cpu"], use_cuda=False)
            
            if has_cuda and kernels["gpu"] is not None:
                gpu_time = get_execution_time(kernels["gpu"], use_cuda=True)
                ratio = cpu_time / gpu_time if gpu_time > 0 else float("inf")
                gpu_str = f"{round(gpu_time, 2):<10}"
                ratio_str = f"{round(ratio, 2)}x"
            else:
                gpu_str = f"{'N/A':<10}"
                ratio_str = "N/A"

            print(f"{name:<24} | {round(cpu_time, 2):<10} | {gpu_str} | {ratio_str}")
        print()


def show_conclusions():
    """Выводы по работе (Задание 3.4)"""
    print("--- Аналитический отчет (Пункт 3.4) ---")
    print("1.  Самое масштабное ускорение (часто в десятки и сотни раз) получает матричное умножение (torch.matmul). Эта операция имеет высокую вычислительную сложность, идеально распараллеливается на тысячи ядер графического процессора, эффективно используя тензорные ядра.")
    print("2. Простые операции, такие как создание маленьких тензоров или копирование легких структур данных, могут выполняться на GPU медленнее. Причина в накладных расходах (overhead) на запуск ядер CUDA драйвером, синхронизацию потоков, архитектурная задержка обращения к памяти GPU (latency), которая выше, чем у кэш-памяти CPU.")
    print("3. С увеличением матриц эффективность GPU возрастает, так как аппаратные вычислительные блоки загружаются более полно.")
    print("4. Происходит копирование через шину PCI-Express (tensor.to('cuda')). Это одна из самых 'узких' и медленных операций в глубоком обучении. Если алгоритм постоянно перегоняет данные туда и обратно ради простых вычислений, общая скорость программы будет сильно ограничена пропускной способностью шины.")


if __name__ == "__main__":
    # Проверка работоспособности таймера на маленьком примере
    sample = torch.ones((10, 10))
    check_time = get_execution_time(lambda: sample + sample, use_cuda=False, warmup_runs=1, total_runs=2)
    assert check_time >= 0
    
    run_benchmarks()
    show_conclusions()
