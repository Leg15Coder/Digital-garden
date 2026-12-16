==Опр.== **Fiber** *(Green Thread, файбер)* - легковесный кооперативный поток выполнения в пространстве пользователя (userspace), обладающий собственным стеком, выделенным в куче или через отображение памяти (`mmap`).

Планирование файберов обычно выполняется поверх [[Thread Pool|пула потоков]] ОС без обращения к планировщику ядра при переключении задач.

### Анатомия стека и соглашение о вызовах (x86-64)

Ключевые регистры архитектуры x86-64:
- `RSP` *(Stack Pointer)* - текущая вершина стека (стек растёт от старших адресов к младшим).
- `RBP` *(Base Pointer)* - база текущего стекового фрейма.
- `RIP` *(Instruction Pointer)* - адрес текущей инструкции; инструкция `call` автоматически кладёт адрес возврата на стек.

По System V AMD64 ABI регистры делятся на две группы:
1. **Caller-saved** *(Volatile)*: `RAX`, `RCX`, `RDX`, `RSI`, `RDI`, `R8`-`R11`. Вызываемая функция вправе их перезаписывать; при необходимости их сохраняет вызывающий код.
2. **Callee-saved** *(Non-volatile)*: `RBX`, `RBP`, `R12`-`R15`. Вызываемая функция обязана сохранить их на стеке и восстановить перед `ret`.

### Переключение контекста *(Context Switch)*

==Опр.== **Переключение контекста файбера** - контролируемый переход со стека одного файбера на стек другого в userspace без участия ядра ОС.

> [!IMPORTANT] Деталь реализации через ABI
> Поскольку `switch_context(from, to)` оформлена как обычный вызов функции C++, компилятор автоматически сохраняет все *caller-saved* регистры перед `call`. В ассемблерном коде достаточно вручную сохранить только **callee-saved регистры** и `RSP`.

```asm
; System V AMD64 ABI: RDI = Context* from_ctx, RSI = Context* to_ctx
global switch_context

switch_context:
    ; Сохраняем контекст текущего файбера (RIP уже на стеке после call)
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [rdi], rsp          ; from_ctx->rsp = RSP

    ; Активируем контекст целевого файбера
    mov rsp, [rsi]          ; RSP = to_ctx->rsp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret                     ; Снимает RIP с нового стека и прыгает в целевой файбер
```

### Фабрикация начального стека

Чтобы первый `switch_context` на новый файбер корректно запустил функцию-трамплин `fiber_trampoline`, стек при создании размечается вручную:

```text
[ Старшие адреса (дно стека) ]
  | ...
  | [Адрес fiber_trampoline]   <-- Сюда перейдёт 'ret' после pop'ов
  | [Фиктивный R15 (0)]
  | [Фиктивный R14 (0)]
  | [Фиктивный R13 (0)]
  | [Фиктивный R12 (0)]
  | [Фиктивный RBP (0)]
  | [Фиктивный RBX (0)]        <-- Сюда указывает Context::rsp
[ Младшие адреса (вершина стека) ]
```

```cpp
struct Context {
    void* rsp;
};

extern "C" void switch_context(Context* from, Context* to);

void fiber_trampoline() {
    Fiber* current = Scheduler::Current();
    current->RunUserFunction();
    current->SetState(FiberState::DEAD);
    Scheduler::TerminateCurrent();
}

void setup_context(Context* ctx, void* stack_bytes, size_t stack_size) {
    uint8_t* stack_top = static_cast<uint8_t*>(stack_bytes) + stack_size;
    // Выравнивание стека по 16 байт согласно System V AMD64 ABI
    auto* rsp = reinterpret_cast<uint64_t*>(reinterpret_cast<uintptr_t>(stack_top) & ~uintptr_t{15});

    *(--rsp) = reinterpret_cast<uint64_t>(fiber_trampoline);
    for (int i = 0; i < 6; ++i) {
        *(--rsp) = 0; // Место под RBX, RBP, R12-R15
    }
    ctx->rsp = rsp;
}
```

### Планировщик *(Scheduler)* и жизненный цикл

Состояния файбера:

```cpp
enum class FiberState {
    RUNNING,   // Исполняется системным потоком
    READY,     // Готов к выполнению, находится в очереди планировщика
    SUSPENDED, // Приостановлен на примитиве синхронизации или I/O
    DEAD       // Завершён, ожидает освобождения стека
};
```

![[4_стадии_жизни_файбера.png]]

```cpp
class Fiber : public IntrusiveNode {
public:
    explicit Fiber(std::function<void()> func, size_t stack_size = 64 * 1024)
        : user_func_(std::move(func)), stack_size_(stack_size) {
        stack_bytes_ = std::malloc(stack_size_);
        setup_context(&context_, stack_bytes_, stack_size_);
    }

    ~Fiber() { std::free(stack_bytes_); }

    Context* GetContext() { return &context_; }
    void SetState(FiberState state) { state_ = state; }
    FiberState GetState() const { return state_; }
    void RunUserFunction() { user_func_(); }

private:
    Context context_{};
    std::function<void()> user_func_;
    void* stack_bytes_;
    size_t stack_size_;
    FiberState state_ = FiberState::READY;
};

class Scheduler {
public:
    static Scheduler* Instance() {
        static thread_local Scheduler scheduler;
        return &scheduler;
    }

    static Fiber* Current() { return Instance()->current_fiber_; }

    void Yield() {
        Fiber* from = current_fiber_;
        from->SetState(FiberState::READY);
        run_queue_.PushBack(from);

        Fiber* to = static_cast<Fiber*>(run_queue_.PopFront());
        if (!to) return;

        to->SetState(FiberState::RUNNING);
        current_fiber_ = to;
        switch_context(from->GetContext(), to->GetContext());
    }

    static void TerminateCurrent() { Instance()->ExitCurrent(); }

private:
    void ExitCurrent() {
        Fiber* from = current_fiber_;
        Fiber* to = static_cast<Fiber*>(run_queue_.PopFront());

        if (to) {
            to->SetState(FiberState::RUNNING);
            current_fiber_ = to;
            switch_context(from->GetContext(), to->GetContext());
        } else {
            current_fiber_ = nullptr;
            switch_context(from->GetContext(), &main_context_);
        }
    }

    IntrusiveQueue run_queue_;
    Fiber* current_fiber_ = nullptr;
    Context main_context_{};
};
```

> [!WARNING] Утилизация стека завершённого файбера
> Вызывать `delete` или `free()` для объекта `Fiber` внутри кода самого этого файбера запрещено: освобождение стека, на котором процессор исполняет текущие инструкции, немедленно приведёт к `Segmentation Fault`. Завершённый файбер переводится в состояние `DEAD`, переключает контекст на другой файбер или поток планировщика, и лишь затем его память освобождается извне.

### Детерминированное тестирование: Fault Injection

Поскольку переключение файберов целиком управляется планировщиком в userspace, многопоточный код с примитивами синхронизации можно тестировать детерминированно. Для воспроизведения редких состояний гонки используется **Fault Injection** - в ключевые точки примитивов синхронизации (перед захватом, после освобождения) встраиваются вызовы `InjectFault()`, передающие управление тестовому движку для управляемого переключения файберов.

---
