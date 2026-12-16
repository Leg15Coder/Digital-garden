==Опр.== **MPMC-очередь** *(Multi-Producer Multi-Consumer, очередь Д. Вьюкова)* - ограниченная по ёмкости конкурентная очередь на базе [[Кольцевой буфер|кольцевого буфера]], в которой множество продюсеров и консьюмеров работают параллельно без единого глобального мьютекса и без динамических аллокаций на операцию.

> [!INFO] Прогресс
> В отличие от классических [[Lock-freedom|lock-free]] структур с динамическими списками, ограниченная очередь Вьюкова использует послотовую атомарную синхронизацию: между захватом билета и обновлением `sequence` поток на короткое время «владеет» конкретной ячейкой.

### Архитектура структуры данных

1. **Массив ячеек `buffer_`** фиксированной ёмкости $N = 2^k$ (степень двойки позволяет заменять деление по модулю битовой маской `pos & (N - 1)`).
2. **Каждая ячейка `Cell`** содержит:
   - полезную нагрузку `T data`;
   - атомарный счётчик последовательности `std::atomic<size_t> sequence`.
3. **Глобальные счётчики-билеты:**
   - `enqueue_pos_` - индекс следующего слота для продюсеров;
   - `dequeue_pos_` - индекс следующего слота для консьюмеров.

Начальное состояние: $\forall i \in \{0, \dots, N - 1\}\ :\ \text{buffer}[i].\text{sequence} = i$.

![[Кольцевой_буфер_MPMC_очереди.png]]

### Реализация на C++

```cpp
#include <atomic>
#include <cstdint>
#include <new>
#include <utility>
#include <vector>

template <typename T>
class MPMCQueue {
public:
    // Ёмкость capacity обязана быть степенью двойки (>= 2)
    explicit MPMCQueue(size_t capacity)
        : buffer_(capacity), buffer_mask_(capacity - 1) {
        for (size_t i = 0; i < capacity; ++i) {
            buffer_[i].sequence.store(i, std::memory_order_relaxed);
        }
    }

    bool Enqueue(const T& data) {
        return EnqueueImpl(data);
    }

    bool Enqueue(T&& data) {
        return EnqueueImpl(std::move(data));
    }

    bool Dequeue(T& data) {
        Cell* cell;
        size_t pos = dequeue_pos_.load(std::memory_order_relaxed);

        while (true) {
            cell = &buffer_[pos & buffer_mask_];
            size_t seq = cell->sequence.load(std::memory_order_acquire);
            intptr_t diff = static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos + 1);

            if (diff == 0) {
                if (dequeue_pos_.compare_exchange_weak(
                        pos, pos + 1, std::memory_order_relaxed)) {
                    break;
                }
            } else if (diff < 0) {
                return false; // Очередь пуста
            } else {
                pos = dequeue_pos_.load(std::memory_order_relaxed);
            }
        }

        data = std::move(cell->data);
        // pos + buffer_mask_ + 1 == pos + capacity: ячейка готова к следующему кругу записи
        cell->sequence.store(pos + buffer_mask_ + 1, std::memory_order_release);
        return true;
    }

private:
    template <typename U>
    bool EnqueueImpl(U&& data) {
        Cell* cell;
        size_t pos = enqueue_pos_.load(std::memory_order_relaxed);

        while (true) {
            cell = &buffer_[pos & buffer_mask_];
            size_t seq = cell->sequence.load(std::memory_order_acquire);
            intptr_t diff = static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos);

            if (diff == 0) {
                if (enqueue_pos_.compare_exchange_weak(
                        pos, pos + 1, std::memory_order_relaxed)) {
                    break;
                }
            } else if (diff < 0) {
                return false; // Очередь полна
            } else {
                pos = enqueue_pos_.load(std::memory_order_relaxed);
            }
        }

        cell->data = std::forward<U>(data);
        cell->sequence.store(pos + 1, std::memory_order_release);
        return true;
    }

    struct alignas(std::hardware_destructive_interference_size) Cell {
        std::atomic<size_t> sequence;
        T data;
    };

    std::vector<Cell> buffer_;
    const size_t buffer_mask_;

    alignas(std::hardware_destructive_interference_size) std::atomic<size_t> enqueue_pos_{0};
    alignas(std::hardware_destructive_interference_size) std::atomic<size_t> dequeue_pos_{0};
};
```

### Пошаговая логика `sequence` и барьеров памяти

1. **Продюсер (`Enqueue`):** вычисляет $\text{diff} = \text{seq} - \text{pos}$.
   - $\text{diff} = 0$: слот свободен на текущем круге $\implies$ пытается забрать билет `pos` через CAS; при успехе пишет `cell->data` и публикует $\text{sequence} = \text{pos} + 1$ с `memory_order_release`.
   - $\text{diff} < 0$: `pos` ушёл на следующий оборот, а консьюмеры ещё не вычитали слот $\implies$ очередь полна (`return false`).
   - $\text{diff} > 0$: поток отстал $\implies$ перечитывает `enqueue_pos_`.
2. **Консьюмер (`Dequeue`):** вычисляет $\text{diff} = \text{seq} - (\text{pos} + 1)$, т.к. продюсер, завершивший запись на позиции `pos`, выставил `sequence = pos + 1`.
   - $\text{diff} = 0$: данные готовы $\implies$ забирает билет `pos`, извлекает `cell->data` и освобождает ячейку на следующий оборот ($\text{sequence} = \text{pos} + N$) с `memory_order_release`.
   - $\text{diff} < 0$: продюсер ещё не завершил запись $\implies$ очередь пуста (`return false`).
3. **Почему `enqueue_pos_` и `dequeue_pos_` используют `relaxed`:** билеты лишь распределяют индексы ячеек между потоками; вся видимость полезной нагрузки `cell->data` синхронизируется парами `release` / `acquire` на `cell->sequence`.
4. **Борьба с False Sharing:** `Cell`, `enqueue_pos_` и `dequeue_pos_` выровнены по `std::hardware_destructive_interference_size` ($64\text{ байта}$), чтобы соседние ячейки и глобальные указатели не попадали в одну кэш-линию и не вызывали взаимных инвалидаций кэша.

### Асимптотика

1. Сложность по времени: $O(1)$ на `Enqueue` и `Dequeue` без конкуренции; при конкуренции $p$ потоков - $O(p)$ попыток CAS на билет.
2. Сложность по памяти: $O(N)$, где $N$ - фиксированная ёмкость буфера (выровнена по размеру кэш-линии на каждую ячейку).

---
