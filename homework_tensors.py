import torch

def run_task_1_1():
    """1.1 Создание тензоров"""
    print("--- Задача 1.1: Создание тензоров ---")
    
    # 3x4, случайные числа от 0 до 1
    t_rand = torch.rand(3, 4)
    # 2x3x4, заполненный нулями
    t_zeros = torch.zeros(2, 3, 4)
    # 5x5, заполненный единицами
    t_ones = torch.ones(5, 5)
    # 4x4 с числами от 0 до 15
    t_range = torch.arange(16).reshape(4, 4)
    
    print(f"Случайный (3x4):\n{t_rand}\n")
    print(f"Нулевой (2x3x4) shape: {t_zeros.shape}\n")
    print(f"Единичный (5x5):\n{t_ones}\n")
    print(f"Диапазон 0-15 (4x4):\n{t_range}\n")

def run_task_1_2():
    """1.2 Операции с тензорами"""
    print("--- Задача 1.2: Операции с тензорами ---")
    
    A = torch.rand(3, 4)
    B = torch.rand(4, 3)
    
    # Транспонирование
    A_T = A.T
    # Матричное умножение
    matmul_res = torch.matmul(A, B)
    # Поэлементное умножение A и B.T (размерности должны совпадать: 3x4 и 3x4)
    elementwise_res = A * B.T
    # Сумма всех элементов
    total_sum = A.sum()
    
    print(f"Транспонированный A (4x3) shape: {A_T.shape}")
    print(f"Матричное умножение A @ B (3x3):\n{matmul_res}")
    print(f"Поэлементное умножение A * B.T (3x4):\n{elementwise_res}")
    print(f"Сумма всех элементов A: {total_sum.item():.4f}\n")

def run_task_1_3():
    """1.3 Индексация и срезы"""
    print("--- Задача 1.3: Индексация и срезы ---")
    
    # Тензор 5x5x5 для демонстрации заполним последовательными числами
    tensor_3d = torch.arange(125).reshape(5, 5, 5)
    
    # Первая строка (первого среза по первой оси)
    first_row = tensor_3d[0, 0, :]
    # Последний столбец (последние элементы строк первого среза)
    last_col = tensor_3d[0, :, -1]
    # Подматрица 2x2 из центра
    center_submatrix = tensor_3d[2, 2:4, 2:4]
    # Все элементы с четными индексами вдоль всех осей
    even_elements = tensor_3d[::2, ::2, ::2]
    
    print(f"Первая строка:\n{first_row}")
    print(f"Последний столбец:\n{last_col}")
    print(f"Центр 2x2 (из центрального пласта):\n{center_submatrix}")
    print(f"Форма тензора из чётных индексов: {even_elements.shape}\n")

def run_task_1_4():
    """1.4 Работа с формами"""
    print("--- Задача 1.4: Работа с формами ---")
    
    base_tensor = torch.arange(24)
    
    shapes = [(2, 12), (3, 8), (4, 6), (2, 3, 4), (2, 2, 2, 3)]
    for sh in shapes:
        reshaped = base_tensor.reshape(sh)
        print(f"Преобразовано в форму {sh}, итоговый shape: {reshaped.shape}")

if __name__ == "__main__":
    run_task_1_1()
    run_task_1_2()
    run_task_1_3()
    run_task_1_4()
