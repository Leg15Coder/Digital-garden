==Опр.== **Thread Pool** *(пул потоков)* - паттерн управления потоками, при котором заранее создаётся фиксированный набор рабочих потоков, существующих всё время жизни пула и многократно выполняющих поступающие задачи из общей очереди.

Пул потоков решает [[Жизненный цикл TCP-сервера#Проблема однопоточной модели и проблема C10k|проблему C10k]] в части накладных расходов на постоянное создание потоков ОС (`std::thread`) и неконтролируемый рост их числа.

### Реализация Thread Pool на базе [[Condvar|условной переменной]]

```cpp
#include <condition_variable>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <utility>
#include <vector>

class ThreadPool {
public:
    explicit ThreadPool(size_t threads) {
        for (size_t i = 0; i < threads; ++i) {
            workers_.emplace_back([this] {
                while (true) {
                    std::function<void()> task;
                    {
                        std::unique_lock<std::mutex> lock(queue_mutex_);
                        cv_.wait(lock, [this] {
                            return stop_ || !tasks_.empty();
                        });

                        if (stop_ && tasks_.empty()) {
                            return;
                        }

                        task = std::move(tasks_.front());
                        tasks_.pop();
                    }
                    // Выполнение задачи строго ВНЕ критической секции мьютекса
                    task();
                }
            });
        }
    }

    void Enqueue(std::function<void()> task) {
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            tasks_.push(std::move(task));
        }
        cv_.notify_one();
    }

    ~ThreadPool() {
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        for (std::thread& worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

private:
    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> tasks_;
    std::mutex queue_mutex_;
    std::condition_variable cv_;
    bool stop_ = false;
};
```

> [!IMPORTANT] Захват мьютекса и выполнение задачи
> Вызов `task()` обязан выполняться после освобождения `queue_mutex_`. Если запускать задачу под удержанным мьютексом, очередь окажется заблокированной на всё время исполнения `task()`, и пул деградирует до строго последовательного выполнения.

### Уязвимость при блокирующем I/O *(Атака $N$ клиентов)*

Thread Pool из $N$ рабочих потоков уязвим при использовании блокирующего сетевого ввода-вывода (например, блокирующего `read(client_fd, ...)` внутри задачи):
1. $N$ медленных или вредоносных клиентов открывают соединения и не отправляют данных.
2. Все $N$ рабочих потоков забирают эти задачи и блокируются внутри системного вызова `read()`.
3. Пул полностью парализован: $(N + 1)$-й активный клиент попадает в очередь задач, но обрабатывать его некому - сервер переходит в отказ в обслуживании (*Denial of Service*).

> [!WARNING] Область применимости
> Классический Thread Pool эффективен для вычислительных задач (*CPU-bound*) или в связке с неблокирующим вводом-выводом. Блокирующие I/O-вызовы внутри фиксированного пула потоков приводят к исчерпанию воркеров.

---
