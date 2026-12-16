==Опр.== **Корутина** *(Coroutine, сопрограмма)* - функция, способная приостанавливать своё выполнение в определённых точках, сохраняя состояние, и возобновляться позже с места остановки.

В сравнении с [[Future|цепочками callbacks]] корутины позволяют писать асинхронный код в линейном стиле без инверсии управления.

### Stackful vs Stackless корутины

1. **Stackful корутины ([[Fiber|файберы]]):**
   - имеют собственный стек в памяти;
   - приостанавливаются на любой глубине вложенности вызовов;
   - требуют минимальной поддержки со стороны компилятора (переключение реализуется библиотечно подменой регистров).
2. **Stackless корутины *(C++20)*:**
   - не имеют отдельного стека; локальные переменные, переживающие точку приостановки, упаковываются компилятором в компактный **Coroutine Frame** в куче;
   - приостанавливаются только на верхнем уровне своего тела через явные ключевые слова (`co_await`, `co_yield`); вложенная асинхронная цепочка требует, чтобы вызываемые функции также были корутинами;
   - глубокая интеграция в компилятор: функция транслируется в [[Детерминированный конечный автомат|ДКА]].

## Трансляция Stackless корутины в ДКА

Каждая точка `co_await` делит тело корутины на состояния конечного автомата:

```cpp
Task MyCoroutine(int a) {
    int x = a + 5;
    co_await SomeAsyncOperation();
    int y = x * 2;
    co_return y;
}
```

Псевдокод преобразования компилятором:

```cpp
struct MyCoroutine_Frame {
    int __state = 0;
    typename Task::promise_type __promise;
    int a;
    int x;
    int y;
    decltype(SomeAsyncOperation()) __awaiter;
};

void MyCoroutine_Resume(MyCoroutine_Frame* __frame) {
    switch (__frame->__state) {
        case 0: goto __state_0;
        case 1: goto __state_1;
    }

__state_0:
    __frame->x = __frame->a + 5;
    __frame->__awaiter = SomeAsyncOperation();
    if (!__frame->__awaiter.await_ready()) {
        __frame->__state = 1;
        __frame->__awaiter.await_suspend(
            std::coroutine_handle<Task::promise_type>::from_address(__frame));
        return;
    }

__state_1:
    __frame->y = __frame->__awaiter.await_resume() * 2;
    __frame->__promise.return_value(__frame->y);
}
```

> [!INFO] Размещение переменных и оптимизация HALO
> - Локальные переменные, время жизни которых не пересекает `co_await`, компилятор оставляет на обычном аппаратном стеке вызывающего потока.
> - **HALO** *(Heap Allocation Elimination)*: если статический анализ доказывает, что время жизни корутины строго вложено во время жизни вызывающей функции, компилятор может разместить `Coroutine Frame` на стеке вызывающей функции без обращения к куче.

## Внутреннее устройство Stackless корутин в C++20

![[Анатомия_бесстековой_корутины_C++20.png]]

Управление корутиной распределено между тремя сущностями:
1. **Coroutine Frame** - блок памяти в куче (содержит `promise_type`, параметры, переживающие приостановку локальные переменные и индекс состояния ДКА).
2. **Promise Object (`promise_type`)** - объект политики корутины; определяет поведение при старте (`initial_suspend`), завершении (`final_suspend`), возврате значения (`return_value` / `return_void`) и исключениях (`unhandled_exception`).
3. **Coroutine Handle (`std::coroutine_handle<>`)** - невладеющий указатель на фрейм для возобновления (`resume()`) и уничтожения (`destroy()`).

```cpp
class Task {
public:
    struct promise_type;
    using handle_type = std::coroutine_handle<promise_type>;

    struct promise_type {
        Task get_return_object() { return Task(handle_type::from_promise(*this)); }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_value(int value) { value_ = value; }
        void unhandled_exception() { exception_ = std::current_exception(); }

        int value_ = 0;
        std::exception_ptr exception_;
    };

    explicit Task(handle_type handle) : handle_(handle) {}
    ~Task() {
        if (handle_) handle_.destroy();
    }

    void Resume() {
        if (handle_ && !handle_.done()) handle_.resume();
    }

    int GetResult() {
        if (handle_.promise().exception_) std::rethrow_exception(handle_.promise().exception_);
        return handle_.promise().value_;
    }

private:
    handle_type handle_;
};
```

> [!WARNING] Почему `final_suspend` возвращает `std::suspend_always`
> При возврате `std::suspend_never` корутина автоматически уничтожает свой `Coroutine Frame` сразу по завершении. Если держатель `Task` ещё не прочитал результат из `promise_type`, последующее обращение вызовет UB. Возврат `std::suspend_always` удерживает фрейм в памяти до явного `handle_.destroy()` в деструкторе `Task`.

### Механика `co_await`, `co_return` и Symmetric Transfer

Выражение `co_await expr;` разворачивается через интерфейс **Awaiter**:
- `bool await_ready()` - если возвращает `true`, результат уже готов и приостановки не происходит.
- `await_suspend(std::coroutine_handle<> handle)` - вызывается уже после сохранения состояния корутины; регистрирует `handle` в планировщике/Event Loop.
- `await_resume()` - возвращает значение выражения `co_await` (или выбрасывает исключение).

Обычный `return` в корутине запрещён: `co_return expr;` вызывает `promise.return_value(expr)` (или `return_void()`) и переходит к `final_suspend()`.

> [!IMPORTANT] Симметричная передача управления *(Symmetric Transfer)*
> Если `await_suspend()` возвращает `void` или `bool`, управление возвращается вызывающей функции, т.ч. при цепочках переключений корутин растут стековые фреймы вплоть до `Stack Overflow`. В C++20 возврат `std::coroutine_handle<>` из `await_suspend()` заставляет компилятор выполнить прямой tail-call переход в целевую корутину без роста стека (для возврата в поток ОС используется `std::noop_coroutine()`).

```cpp
struct YieldAwaiter {
    bool await_ready() const noexcept { return false; }

    std::coroutine_handle<> await_suspend(std::coroutine_handle<> current) noexcept {
        CoroutineScheduler::Push(current);
        std::coroutine_handle<> next = CoroutineScheduler::Pop();
        return next ? next : std::noop_coroutine();
    }

    void await_resume() noexcept {}
};
```

## Сравнение моделей конкурентности

| Критерий | Потоки ОС | Callbacks | Fibers | Stackless Coroutines |
|---|---|---|---|---|
| **Память на единицу** | $1-8\text{ МБ}$ (стек ОС) | Минимальна (замыкание) | $\sim 64\text{ КБ}$ (стек в userspace) | Минимальна (фрейм в куче, десятки байт) |
| **Глубина приостановки** | Любая (вытеснение ОС) | Нет (выход из функции) | Любая (подмена регистров и `RSP`) | Только верхний уровень (`co_await`) |
| **Переключение контекста** | Микросекунды (syscall, сброс кэшей/TLB) | Наносекунды (вызов функции) | Наносекунды (callee-saved регистры) | Наносекунды (смена индекса ДКА) |
| **Читаемость кода** | Линейный | Вложенность (*Callback Hell*) | Линейный | Линейный с явным `co_await` |
| **Главное ограничение** | Проблема C10k | Нет `try-catch` и циклов | Риск переполнения малого стека | Фрагментация кучи и «окрашивание» функций |

**Правило выбора:** файберы оптимальны для перевода существующей синхронной кодовой базы на асинхронный I/O без переписывания бизнес-логики; stackless корутины - для новых высоконагруженных систем с минимальным потреблением памяти.

---
