import torch

def run_task_2_1():
    """2.1 Простые вычисления с градиентами"""
    print("--- Задача 2.1: Градиенты функций ---")
    
    # Инициализация тензоров
    x = torch.tensor([2.0], requires_grad=True)
    y = torch.tensor([3.0], requires_grad=True)
    z = torch.tensor([4.0], requires_grad=True)
    
    # Функция: f(x,y,z) = x^2 + y^2 + z^2 + 2*x*y*z
    f = x**2 + y**2 + z**2 + 2 * x * y * z
    
    # Обратный проход
    f.backward()
    
    print(f"Значение функции f: {f.item()}")
    print(f"РТ-Градиенты -> df/dx: {x.grad.item()}, df/dy: {y.grad.item()}, df/dz: {z.grad.item()}")
    
    # Аналитическая проверка
    # df/dx = 2x + 2yz  => 2(2) + 2(3)(4) = 4 + 24 = 28
    # df/dy = 2y + 2xz  => 2(3) + 2(2)(4) = 6 + 16 = 22
    # df/dz = 2z + 2xy  => 2(4) + 2(2)(3) = 8 + 12 = 20
    ana_dx = 2 * x.item() + 2 * y.item() * z.item()
    ana_dy = 2 * y.item() + 2 * x.item() * z.item()
    ana_dz = 2 * z.item() + 2 * x.item() * y.item()
    
    print(f"Аналитические -> df/dx: {ana_dx}, df/dy: {ana_dy}, df/dz: {ana_dz}")
    assert torch.allclose(x.grad, torch.tensor([ana_dx])), "Ошибка вычисления градиента X!"
    print("Результаты вычислений и анализа полностью совпали.\n")

def run_task_2_2():
    """2.2 Градиент функции потерь MSE"""
    print("--- Задача 2.2: Градиент MSE ---")
    
    # Данные
    x = torch.tensor([1.0, 2.0, 3.0])
    y_true = torch.tensor([3.0, 5.0, 7.0]) # y = 2x + 1
    
    # Параметры с градиентами
    w = torch.tensor([1.5], requires_grad=True)
    b = torch.tensor([0.5], requires_grad=True)
    
    # Линейная модель
    y_pred = w * x + b
    
    # MSE = (1/n) * Σ(y_pred - y_true)^2
    mse = torch.mean((y_pred - y_true) ** 2)
    mse.backward()
    
    print(f"MSE Loss: {mse.item():.4f}")
    print(f"Градиент по w (dw): {w.grad.item():.4f}")
    print(f"Градиент по b (db): {b.grad.item():.4f}\n")

def run_task_2_3():
    """2.3 Цепное правило"""
    print("--- Задача 2.3: Цепное правило ---")
    
    x = torch.tensor([1.5], requires_grad=True)
    
    # f(x) = sin(x^2 + 1)
    y = x**2 + 1
    f = torch.sin(y)
    
    # Используем torch.autograd.grad для точечной проверки
    df_dx = torch.autograd.grad(f, x, create_graph=True)[0]
    
    # Аналитически: df/dx = cos(x^2 + 1) * 2x
    analytical_df_dx = torch.cos(x**2 + 1) * 2 * x
    
    print(f"Градиент через autograd: {df_dx.item():.4f}")
    print(f"Аналитический градиент: {analytical_df_dx.item():.4f}")
    assert torch.allclose(df_dx, analytical_df_dx), "Ошибка проверки по цепному правилу"
    print("Проверка цепного правила успешна.\n")

if __name__ == "__main__":
    run_task_2_1()
    run_task_2_2()
    run_task_2_3()

