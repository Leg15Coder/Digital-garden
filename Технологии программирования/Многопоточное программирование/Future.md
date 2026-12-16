Для разделения во времени момента **запуска** асинхронной задачи и момента **получения её результата** используется пара примитивов `Future` и `Promise`.

==Опр.== **Future** - клиентский объект-канал, предоставляющий интерфейс доступа к результату асинхронной операции, который может быть ещё не вычислен:
- `IsReady()` - неблокирующая проверка готовности результата;
- `Wait()` - блокирует текущий поток до завершения операции;
- `GetResult()` *(`.get()`)* - возвращает значение (при необходимости вызывает `Wait()`) или пробрасывает сохранённое исключение.

==Опр.== **Promise** - серверный (записывающий) конец канала связи, через который исполнитель публикует итог операции:
- `SetValue(value)` - записывает результат и переводит ассоциированную `Future` в состояние готовности;
- `SetException(exception_ptr)` - сохраняет исключение при аварийном завершении задачи.

```mermaid
flowchart LR
    P["Promise (SetValue / SetException)"] -->|пишет под lock| S["SharedState (result, is_ready, mutex, cv)"]
    S -->|читает / ждёт| F["Future (IsReady / Wait / GetResult)"]
```

## Устройство `std::promise` и `std::future` (C++11)

`std::promise` и `std::future` являются легковесными ручками-указателями на общий объект в куче - **Shared State**:

```cpp
template <typename T>
struct SharedState {
    std::variant<std::monostate, T, std::exception_ptr> result;
    std::atomic<bool> is_ready{false};
    std::mutex mtx;
    std::condition_variable cv;
};
```

- Производитель в `promise.set_value()` захватывает `mtx`, записывает значение, выставляет `is_ready = true` и вызывает `cv.notify_all()`.
- Потребитель в `future.get()` захватывает `mtx` и, пока `is_ready == false`, ждёт на `cv.wait()`.

> [!FAILURE] Недостатки стандартных `std::future`
> 1. **Отсутствие композиции:** в стандартном `std::future` до C++23 отсутствуют методы `.then()`, `when_all`, `when_any` для построения неблокирующих асинхронных пайплайнов.
> 2. **Тяжеловесность:** каждая пара аллоцирует `SharedState` в куче и создаёт системные мьютекс и condvar ОС.
> 3. **Одноразовость:** `.get()` перемещает (*move*) значение из `SharedState`; повторный вызов приводит к исключению (для многократного чтения требуется `std::shared_future`).
> 4. **Блокирующий деструктор `std::async`:** `std::future`, возвращённая из `std::async(std::launch::async, ...)`, блокирует поток в деструкторе до завершения задачи, если результат не был забран.

## Проблема Callback Hell и комбинаторы Future

==Опр.== **Callback** - функция обратного вызова, передаваемая в асинхронную операцию и исполняемая автоматически по её завершении.

==Опр.== **Callback Hell** - деградация структуры кода за счёт глубокой вложенности обратных вызовов при цепочке зависимых асинхронных операций:

```cpp
WhenRpcCallFinished(input, [](Output output) {
    ReadFileAsynchronously(output.filePath, [](Buffer buffer) {
        WriteToDatabaseAsynchronously(buffer, [](Status status) {
            // ...
        });
    });
});
```

Недостатки: инверсия управления (код растёт вправо), невозможность использовать обычные `try-catch` и трудность декомпозиции.

==Опр.== **Continuation** - прикрепление callback к `Future` (`.then()` / `.thenValue()`), автоматически запускаемого при переходе `Future` в состояние готовности.

==Опр.== **Chaining** - построение линейной цепочки последовательных continuations без вложенности:

```cpp
Future<Status> f2 = SomeRpcCall(input)
    .thenValue([](Output output) {
        return ReadFileAsynchronously(output.filePath); // возвращает Future<Buffer>
    })
    .thenValue([](Buffer buffer) {
        return WriteToDatabaseAsynchronously(buffer);   // возвращает Future<Status>
    });
```

==Опр.== **Combining** - параллельная композиция нескольких `Future`:
1. **`when_all` / `collect_all`:** возвращает агрегированную `Future`, готовую после завершения **всех** входных задач.
2. **`when_any` / `collect_any`:** становится готовой после завершения **первой** из входных задач.

## Executors

==Опр.== **Executor** - абстракция планирования вычислений, определяющая, *где и как* (в каком потоке или контексте) будет физически выполнена задача:

```cpp
struct IExecutor {
    using Task = std::function<void()>;
    virtual void Execute(Task task) = 0;
    virtual ~IExecutor() = default;
};
```

Без явного executor continuation выполняется в контексте того потока, который вызвал `promise.set_value()`, что способно заблокировать критичный поток или породить гонку данных.

Основные виды executors:
1. **`ThreadedExecutor`** - создаёт отдельный `std::thread` на каждую задачу (высокие накладные расходы, на практике используется редко).
2. **`ThreadPoolExecutor`** - исполняет задачи на фиксированном [[Thread Pool|пуле потоков]].
3. **`SerializedExecutor`** *(Strand)* - декоратор над другим executor, гарантирующий **строго последовательное** выполнение задач, переданных в него. Позволяет безопасно работать с разделяемым состоянием объекта без явных мьютексов.

Переключение контекста выполнения задаётся методом `.via(IExecutor*)`:

```cpp
ThreadPoolExecutor pool(4);
Promise<int> p;

Future<int> f = p.getSemiFuture().via(&pool);
auto f2 = std::move(f).thenValue([](int result) {
    return result * 2; // Гарантированно выполнится в одном из потоков pool
});
```

---
