Для предотвращения блокировки рабочих потоков [[Thread Pool|пула потоков]] на медленных сетевых соединениях сокеты переводятся в неблокирующий режим, а ожидание готовности делегируется механизмам ядра ОС.

## 1. Неблокирующий режим сокетов и Busy Loop Polling

Перевод файлового дескриптора в неблокирующий режим выполняется через системный вызов `fcntl`:

```cpp
int flags = fcntl(client_fd, F_GETFL, 0);
fcntl(client_fd, F_SETFL, flags | O_NONBLOCK);
```

Поведение `read()` и `write()`:
- если данные/место в буфере есть - операция выполняется и возвращает количество байт;
- если данных нет - вызов не усыпляет поток, а немедленно возвращает `-1` с `errno == EAGAIN` или `errno == EWOULDBLOCK`.

Наивная схема **Busy Loop Polling** хранит все клиентские дескрипторы в массиве и опрашивает их по кругу:

```cpp
while (server_is_running) {
    for (auto it = clients.begin(); it != clients.end(); ) {
        char buffer[1024];
        ssize_t bytes = read(*it, buffer, sizeof(buffer));

        if (bytes > 0) {
            HandleData(buffer, bytes);
            ++it;
        } else if (bytes == -1 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            ++it;
        } else {
            close(*it);
            it = clients.erase(it);
        }
    }
}
```

**Недостатки Busy Loop Polling:**
1. **Утилизация CPU $100\%$:** поток никогда не спит, непрерывно выполняя холостые системные вызовы.
2. **Линейная деградация $O(N)$:** при $N = 10\,000$ подключений и одном активном клиенте сервер вынужден совершать $N$ системных вызовов на каждый цикл опроса.

## 2. Мультиплексоры ввода-вывода

==Опр.== **Мультиплексирование I/O** - механизм ядра ОС, позволяющий одному потоку усыпляться и пробуждаться только тогда, когда хотя бы один из отслеживаемых файловых дескрипторов готов к операции чтения/записи.

### `select` и `poll`

- **`select`:** передаёт ядру битовые маски `fd_set`. Ограничен константой `FD_SETSIZE` (обычно $1024$ дескриптора), требует повторного копирования масок между userspace и ядром на каждый вызов и линейного сканирования всех битов ($O(N)$).
- **`poll`:** принимает массив структур `pollfd`, снимая ограничение в $1024$ сокета, но по-прежнему копирует весь массив длины $N$ в ядро при каждом вызове и требует $O(N)$ обхода для поиска готовых сокетов.

### `epoll` *(Linux)* и паттерн Reactor

В отличие от `select`/`poll`, `epoll` хранит таблицу отслеживаемых дескрипторов внутри ядра ОС (на базе красно-чёрного дерева и очереди готовых событий):
- `epoll_create1(0)` - создаёт экземпляр epoll в ядре.
- `epoll_ctl(...)` - добавляет, изменяет или удаляет сокет за $O(\log N)$ один раз при подключении/отключении.
- `epoll_wait(...)` - блокирует поток до появления событий и возвращает массив **только готовых** дескрипторов за $O(K)$, где $K$ - число сработавших сокетов ($K \le N$).

**Паттерн Reactor:** выделенный поток крутит цикл `epoll_wait()`, а готовые задачи чтения/обработки передаёт в пул потоков (в режиме edge-triggered `EPOLLET` для исключения повторного срабатывания до вычитки).

```cpp
constexpr int MAX_EVENTS = 64;

int main() {
    int server_sock = socket(AF_INET, SOCK_STREAM, 0);
    // ... bind(), listen() ...

    int epfd = epoll_create1(0);

    epoll_event ev{};
    ev.events = EPOLLIN;
    ev.data.fd = server_sock;
    epoll_ctl(epfd, EPOLL_CTL_ADD, server_sock, &ev);

    std::vector<epoll_event> events(MAX_EVENTS);

    while (true) {
        int ready = epoll_wait(epfd, events.data(), MAX_EVENTS, -1);
        if (ready < 0) break;

        for (int i = 0; i < ready; ++i) {
            int fd = events[i].data.fd;

            if (fd == server_sock) {
                int client_fd = accept(server_sock, nullptr, nullptr);
                epoll_event client_ev{};
                client_ev.events = EPOLLIN; // В многопоточном пуле добавляется | EPOLLET
                client_ev.data.fd = client_fd;
                epoll_ctl(epfd, EPOLL_CTL_ADD, client_fd, &client_ev);
            } else {
                char buffer[1024];
                ssize_t bytes = read(fd, buffer, sizeof(buffer));
                if (bytes > 0) {
                    write(fd, buffer, bytes);
                } else {
                    epoll_ctl(epfd, EPOLL_CTL_DEL, fd, nullptr);
                    close(fd);
                }
            }
        }
    }

    close(server_sock);
    close(epfd);
}
```

## 3. Асинхронный ввод-вывод: `io_uring`

`epoll` остаётся **синхронным** механизмом уведомления о готовности: после `epoll_wait()` поток всё равно обязан выполнить системный вызов `read()` / `write()`, чтобы ядро скопировало данные между буфером ядра и буфером приложения.

==Опр.== **`io_uring`** - интерфейс истинно асинхронного ввода-вывода в Linux, использующий общую память (`mmap`) между userspace и ядром ОС с двумя кольцевыми буферами без блокировок:
1. **SQ** *(Submission Queue, очередь отправки)* - приложение помещает заявки **SQE** *(Submission Queue Entry)*: тип операции (`ACCEPT`, `READ`, `WRITE`), дескриптор и адрес пользовательского буфера.
2. **CQ** *(Completion Queue, очередь завершения)* - ядро помещает результаты **CQE** *(Completion Queue Entry)* после физического завершения операции и копирования данных в буфер приложения.

Синхронизация указателей головы и хвоста `SQ` и `CQ` выполняется атомарными операциями с семантикой `acquire` / `release`.

![[Архитектура_epoll_и_io_uring.png]]

> [!SUCCESS] Преимущества `io_uring`
> 1. **Минимум системных вызовов:** в режиме `SQPOLL` или при пакетной отправке (`batching`) сотни операций обрабатываются без переключений контекста на каждый `read`/`write`.
> 2. **Унифицированность:** одинаково асинхронно работает как с сокетами, так и с дисковыми файлами (в отличие от `epoll`, неприменимого к обычным файлам).

> [!FAILURE] Недостатки `io_uring`
> 1. Требует относительно свежих версий ядра Linux ($\ge 5.1$, для полноценной работы сетевых серверов - $\ge 5.10+$).
> 2. Повышенная сложность отладки и управления жизненным циклом буферов (буфер обязан жить до получения `CQE`).
> 3. Ограничения безопасности: в контейнерных средах (Docker, Kubernetes) системные вызовы `io_uring` нередко отключены профилем `seccomp` по умолчанию.

```cpp
struct RequestInfo {
    int type; // 1 = ACCEPT, 2 = READ
    int fd;
    char buffer[1024];
};

void RunIoUringServer(int server_fd) {
    struct io_uring ring;
    io_uring_queue_init(256, &ring, 0);

    io_uring_sqe* sqe = io_uring_get_sqe(&ring);
    auto* req = new RequestInfo{1, server_fd, {}};

    io_uring_prep_accept(sqe, server_fd, nullptr, nullptr, 0);
    io_uring_sqe_set_data(sqe, req);
    io_uring_submit(&ring);

    io_uring_cqe* cqe = nullptr;
    while (true) {
        io_uring_wait_cqe(&ring, &cqe);
        auto* completed = static_cast<RequestInfo*>(io_uring_cqe_get_data(cqe));
        int res = cqe->res;

        if (completed->type == 1 && res >= 0) {
            int client_fd = res;

            io_uring_sqe* read_sqe = io_uring_get_sqe(&ring);
            auto* read_req = new RequestInfo{2, client_fd, {}};
            io_uring_prep_read(read_sqe, client_fd, read_req->buffer, sizeof(read_req->buffer), 0);
            io_uring_sqe_set_data(read_sqe, read_req);

            // Перезарядка ACCEPT для следующего клиента...
            io_uring_submit(&ring);
        } else if (completed->type == 2 && res > 0) {
            // Данные уже скопированы ядром в completed->buffer
            // Формирование SQE на WRITE...
        }

        io_uring_cqe_seen(&ring, cqe);
        delete completed;
    }
}
```

## Сравнение механизмов и асимптотика

| Механизм | Модель I/O | Регистрация `fd` | Ожидание/поиск событий | Ограничение на число `fd` |
|---|---|---|---|---|
| **Busy Loop** | Неблокирующий опрос | - | $O(N)$ syscalls на цикл | Нет |
| **`select`** | Синхронный мультиплексор | $O(N)$ каждый вызов | $O(N)$ скан битовой маски | `FD_SETSIZE` ($1024$) |
| **`poll`** | Синхронный мультиплексор | $O(N)$ каждый вызов | $O(N)$ обход массива | Нет |
| **`epoll`** | Синхронный мультиплексор | $O(\log N)$ однократно | $O(K)$ готовых событий | Нет |
| **`io_uring`** | Истинно асинхронный | Не требуется (SQE) | $O(K)$ CQE через shared memory | Нет |

### Асимптотика

1. Сложность по времени: для `epoll` обработка $K$ активных из $N$ подключений занимает $O(K)$ на итерацию `epoll_wait` и $O(\log N)$ на подключение/отключение клиента; в `io_uring` постановка заявки и снятие `CQE` - $O(1)$ в кольцевых буферах.
2. Сложность по памяти: $O(N)$ на хранение контекстов $N$ открытых соединений (в ядре для `epoll` или в кольцевых буферах `SQ`/`CQ` + буферах запросов для `io_uring`).

---
