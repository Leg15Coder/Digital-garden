В [[Skip-gram (Word2Vec)|Skip-gram]] для каждого центрального слова $w_t$ запускается до $2m$ отдельных задач предсказания контекстных слов, что даёт $O(m \cdot k \cdot d)$ операций на токен в SGNS и высокий разброс градиента на частых словах. Архитектура **CBOW** *(Continuous Bag-of-Words)* переворачивает постановку: весь контекст окна усредняется в единый вектор, по которому за один шаг предсказывается центральное слово $w_t$.

Пусть корпус $(w_1, \dots, w_T)$ задан над словарём $V$, $m \in \mathbb{N}$ - максимальный радиус окна, $U \in \mathrm{Mat}_{|V| \times d}(\mathbb{R})$ - матрица входных *(контекстных)* эмбеддингов со строками $u_w^\top$, $V' \in \mathrm{Mat}_{|V| \times d}(\mathbb{R})$ - матрица выходных *(центральных)* эмбеддингов со строками $v_w^\top$. Для каждой позиции $t = \overline{1, T}$ определим мультимножество контекстных слов:$$C_t = \left(w_{t+j}\right)_{\substack{-m \le j \le m \\ j \neq 0}}, \qquad L_t = |C_t| \le 2m$$
==Опр.== **CBOW** *(Continuous Bag-of-Words)* - предсказательная модель статических эмбеддингов, предсказывающая центральное слово $w_t$ по непрерывному агрегированному вектору его двустороннего контекста $C_t$.

==Опр.== **Проекционный слой CBOW** - линейная агрегация *(усреднение)* входных эмбеддингов контекстного окна $C_t$ без функции активации:$$h_t = \frac{1}{L_t} \sum\limits_{c \in C_t} u_c \in \mathbb{R}^d$$*(в ряде реализаций используется сумма $\sum\limits_{c \in C_t} u_c$; деление на $L_t$ выравнивает масштаб на границах текстов и при динамическом окне)*.

==Опр.== **Базовая целевая функция CBOW *(Full Softmax)*** - минимизация среднего отрицательного логарифмического правдоподобия центрального слова при условии контекста:$$\mathcal{J}_{\text{CBOW}}(\theta) = -\frac{1}{T} \sum\limits_{t=1}^{T} \log P(w_t \mid C_t; \, \theta), \qquad P(w \mid C_t; \, \theta) = \frac{\exp(v_w^\top h_t)}{\sum\limits_{w' \in V} \exp(v_{w'}^\top h_t)}$$где $\theta = (U, V')$.

По аналогии с [[Skip-gram (Word2Vec)|SGNS]], полный Softmax заменяют **CBOW-NS** *(Negative Sampling с распределением шума $P_N(w) \propto f(w)^{3/4}$)*:$$J_{\text{CBOW-NS}}(w_t, C_t) = -\log \sigma(v_{w_t}^\top h_t) - \sum\limits_{i=1}^{k} \mathbb{E}_{n_i \sim P_N}\log \sigma(-v_{n_i}^\top h_t)$$либо иерархическим Softmax по дереву Хаффмана с подстановкой $h_t$ вместо $u_w$.

```mermaid
flowchart LR
    subgraph SG ["Skip-gram"]
        direction LR
        W1["w_t"] --> C1["w_{t-1}"]
        W1 --> C2["w_{t+1}"]
    end
    subgraph CB ["CBOW"]
        direction LR
        K1["w_{t-1}"] --> H["h_t = mean(u_c)"]
        K2["w_{t+1}"] --> H
        H --> W2["w_t"]
    end
```

### Механика CBOW и сравнение со Skip-gram

Название **Continuous Bag-of-Words** отражает две особенности:
1. **Симметричность *(Bag-of-Words)*:** усреднение $h_t = \frac{1}{L_t}\sum\limits_{c \in C_t} u_c$ инвариантно к перестановкам слов в окне $C_t$ *(близость соседей частично учитывается лишь за счёт динамического окна $r \sim \text{Uniform}\{1, \dots, m\}$)*.
2. **Непрерывность *(Continuous)*:** вместо разреженных счётчиков контекст представлен плотным вектором $h_t \in \mathbb{R}^d$.

**Поведение на частых и редких словах:**
* В CBOW градиент $\nabla_{h_t} J$ вычисляется один раз на окно и делится на $L_t$ между всеми словами контекста, а редкое центральное слово получает лишь $1$ обновление на позицию $t$ *(в Skip-gram - до $2m$ отдельных обновлений)*.
* Для **частых слов** усреднение контекста сглаживает выбросы, ускоряя сходимость и повышая стабильность представлений.

> [!INFO] Идейный мост к Masked Language Modeling *(BERT)*
> Постановка CBOW - восстановление скрытого центрального слова $w_t$ по двустороннему контексту - является линейным предшественником задачи **MLM** в энкодере BERT *(который заменяет усреднение на глубокий стек двунаправленного self-attention с позиционным кодированием)*.

> [!WARNING] Ограничения CBOW
> 1. **Размывание при большом окне:** при $m \ge 10$ вектор $h_t$ приближается к среднему по корпусу; обычно выбирают $m \in [2, 5]$.
> 2. **Необходимость субсэмплинга:** без отсева частых служебных слов они доминируют в сумме $h_t$.
> 3. **Нет явной факторизации попарной PMI:** нелинейно связанное предсказание по мультимножеству $C_t$ не сводится к простому разложению матрицы $|V| \times |V|$, а также сохраняются общие ограничения статики *(нет OOV и полисемии)*.

### Алгоритм CBOW с Negative Sampling *(CBOW-NS, SGD)*

Вход: корпус $w_1, \dots, w_T$, словарь $V$, размерность $d$, окно $m$, число негативов $k$, порог $t_{\text{sub}}$, шаг $\eta_s$, число эпох $E$.
Выход: матрица $U \in \mathrm{Mat}_{|V| \times d}(\mathbb{R})$ *(или $\frac{1}{2}(U + V')$)*.

1. Инициализировать $U \sim \mathcal{U}(-0.5/d, 0.5/d)$, $V' \leftarrow \mathbf{0}$; по частотам $f(w)$ построить таблицу сэмплирования из $P_N(w) \propto f(w)^{3/4}$.
2. Для $e = 1, \dots, E$ и $\forall t = 1, \dots, T$:
   * Пропустить $w_t$, если $w_t \notin V$ или $\xi \sim \mathcal{U}(0, 1) < P_{\text{drop}}(w_t)$.
   * Сэмплировать $r \sim \text{Uniform}\{1, \dots, m\}$, собрать список $C_t = [w_{t+j} \mid -r \le j \le r, \, j \neq 0, \, 1 \le t+j \le T, \, w_{t+j} \in V]$; если $L_t = |C_t| = 0$, перейти далее.
   * Вычислить $h \leftarrow \frac{1}{L_t} \sum\limits_{c \in C_t} u_c$ и сэмплировать $n_1, \dots, n_k \stackrel{\text{i.i.d.}}{\sim} P_N$.
   * Позитивная пара: $g_+ \leftarrow \sigma(v_{w_t}^\top h) - 1$, $\Delta h \leftarrow g_+ \cdot v_{w_t}$, $v_{w_t} \leftarrow v_{w_t} - \eta g_+ h$.
   * $\forall i = 1, \dots, k$ : $g_i \leftarrow \sigma(v_{n_i}^\top h)$, $\Delta h \leftarrow \Delta h + g_i \cdot v_{n_i}$, $v_{n_i} \leftarrow v_{n_i} - \eta g_i h$.
   * Обновить контекстные векторы: $\forall c \in C_t \ : \ u_c \leftarrow u_c - \frac{\eta}{L_t} \Delta h$.
3. Вернуть $U$ *(или $\frac{1}{2}(U + V')$)*.

### Градиенты CBOW для Full Softmax и Negative Sampling

Пусть $h_t = \frac{1}{L_t}\sum\limits_{c \in C_t} u_c$ *($L_t \ge 1$)*, а $c \in C_t$ входит в мультимножество $C_t$ с кратностью $\mu(c) \ge 1$. Тогда:
1. Для $J_{\text{full}}(w_t, C_t) = -\log P(w_t \mid C_t)$:$$\nabla_{v_{w'}} J_{\text{full}} = \left(P(w' \mid C_t) - \mathbb{I}[w' = w_t]\right) h_t, \qquad \nabla_{h_t} J_{\text{full}} = \mathbb{E}_{w' \sim P(\cdot \mid C_t)}v_{w'} - v_{w_t}, \qquad \nabla_{u_c} J_{\text{full}} = \frac{\mu(c)}{L_t} \nabla_{h_t} J_{\text{full}}$$
2. Для $J_{\text{NS}}(w_t, C_t) = -\log \sigma(v_{w_t}^\top h_t) - \sum\limits_{i=1}^{k} \log \sigma(-v_{n_i}^\top h_t)$:$$\nabla_{v_{w_t}} J_{\text{NS}} = \left(\sigma(v_{w_t}^\top h_t) - 1\right) h_t, \qquad \nabla_{v_{n_i}} J_{\text{NS}} = \sigma(v_{n_i}^\top h_t) h_t$$
$$\nabla_{h_t} J_{\text{NS}} = \left(\sigma(v_{w_t}^\top h_t) - 1\right) v_{w_t} + \sum\limits_{i=1}^{k} \sigma(v_{n_i}^\top h_t) v_{n_i}, \qquad \nabla_{u_c} J_{\text{NS}} = \frac{\mu(c)}{L_t} \nabla_{h_t} J_{\text{NS}}$$

#### Доказательство

1. **Дифференцирование по $v_{w'}$, $v_{n_i}$ и $h_t$.** Повторяя выкладки для Softmax и сигмоиды с заменой $u_w \mapsto h_t$, $c \mapsto w_t$ *(из $J_{\text{full}} = -v_{w_t}^\top h_t + \log \sum\limits_{w' \in V} \exp(v_{w'}^\top h_t)$ и тождеств для $\sigma$)*, получаем выражения для $\nabla_{v_{w'}} J$, $\nabla_{v_{n_i}} J$ и $\nabla_{h_t} J$.
2. **Перенос градиента на $u_c$.** Из $h_t = \frac{1}{L_t}\sum\limits_{w \in V} \mu(w) u_w$ матрица Якоби равна $\frac{\partial h_t}{\partial u_c} = \frac{\mu(c)}{L_t} E_d$. По цепному правилу $\forall$ дифференцируемой $J(h_t)$:$$\nabla_{u_c} J = \left(\frac{\partial h_t}{\partial u_c}\right)^\top \nabla_{h_t} J = \frac{\mu(c)}{L_t} \nabla_{h_t} J$$

### Мажорирование потерь CBOW средней парной потерей предсказания

Пусть $J_{\text{full}}(w_t, C_t) = -\log P_{\text{CBOW}}(w_t \mid C_t)$ - потеря CBOW с полным Softmax *($L_t \ge 1$)*, а $J_{\text{pair}}(w_t \mid c) = -\log \frac{\exp(v_{w_t}^\top u_c)}{\sum\limits_{w' \in V}\exp(v_{w'}^\top u_c)}$ - потеря предсказания $w_t$ по одному контекстному слову $c \in C_t$. Тогда $\forall U, V' \in \mathrm{Mat}_{|V| \times d}(\mathbb{R})$:$$J_{\text{full}}(w_t, C_t) \le \frac{1}{L_t} \sum\limits_{c \in C_t} J_{\text{pair}}(w_t \mid c) \iff P_{\text{CBOW}}(w_t \mid C_t) \ge \left(\prod\limits_{c \in C_t} P_{\text{pair}}(w_t \mid c)\right)^{\frac{1}{L_t}}$$

#### Доказательство

1. **Выпуклость Log-Sum-Exp по $z \in \mathbb{R}^d$.** Для $f(z) = \log \sum\limits_{w' \in V}\exp(v_{w'}^\top z)$ и распределения $p_{w'}(z) = \frac{\exp(v_{w'}^\top z)}{\sum\limits_{x \in V}\exp(v_x^\top z)}$ имеем $\nabla f(z) = \sum\limits_{w' \in V} p_{w'}(z) v_{w'} = \mathbb{E}_{w' \sim p(z)} v_{w'}$, а гессиан равен ковариационной матрице $\nabla^2 f(z) = \mathrm{cov}_{w' \sim p(z)}(v_{w'})$. Т.к. $\forall a \in \mathbb{R}^d \ : \ a^\top \nabla^2 f(z) a = \mathrm{Var}_{w' \sim p(z)}(a^\top v_{w'}) \ge 0$, то $\nabla^2 f(z) \succeq 0 \implies f$ выпукла на $\mathbb{R}^d$.
2. **Неравенство Йенсена.** Поскольку $h_t = \frac{1}{L_t}\sum\limits_{c \in C_t} u_c$ - выпуклая комбинация векторов $\{u_c\}_{c \in C_t}$:$$f(h_t) \le \frac{1}{L_t}\sum\limits_{c \in C_t} f(u_c)$$
3. **Переход к потерям и вероятностям.** Вычитая $v_{w_t}^\top h_t = \frac{1}{L_t}\sum\limits_{c \in C_t} v_{w_t}^\top u_c$, получаем:$$J_{\text{full}}(w_t, C_t) = -v_{w_t}^\top h_t + f(h_t) \le \frac{1}{L_t}\sum\limits_{c \in C_t} \left(-v_{w_t}^\top u_c + f(u_c)\right) = \frac{1}{L_t}\sum\limits_{c \in C_t} J_{\text{pair}}(w_t \mid c)$$Умножая на $-1$ и потенцируя по возрастающей экспоненте, получаем оценку снизу на $P_{\text{CBOW}}(w_t \mid C_t)$.

#### Асимптотика

Для корпуса длины $T$, словаря $|V|$, размерности $d$, окна $m$ *($L_t \le 2m$)*, $k$ негативов и $E$ эпох:
1. **Память:** $\Theta(|V| \cdot d)$ на $U, V'$ и $P_N$ + $O(d)$ буфер $h_t$.
2. **Время на позицию $t$ и на корпус:** сборка и разброс по окну $O(m \cdot d)$, итого Full Softmax - $O(|V| \cdot d)$ *($O(E T |V| d)$)*, Hierarchical Softmax - $O((m + \log |V|) d)$, **CBOW-NS** - $O((m + k) d)$ на токен *($O(E T (m + k) d)$ против $O(E T m k d)$ в SGNS, что при $m = 5, k = 10$ быстрее примерно в $5$ раз)*.

### Сопоставление CBOW и Skip-gram *(Negative Sampling)*

| Характеристика | CBOW *(CBOW-NS)* | Skip-gram *(SGNS)* |
| :---: | :---: | :---: |
| Направление предсказания | Контекст $C_t \to$ центр $w_t$ | Центр $w_t \to$ контекст $C_t$ |
| Обновлений на позицию $t$ | $1$ | $L_t \le 2m$ |
| Сложность на токен $w_t$ | $O((m + k) \cdot d)$ | $O(m \cdot k \cdot d)$ |
| Память | $\Theta(\vert V \vert \cdot d)$ | $\Theta(\vert V \vert \cdot d)$ |
| Качество на частых словах | Высокое *(сглаженный сигнал)* | Хорошее |
| Качество на редких словах | Ниже *(ослаблен в $1/L_t$)* | Выше *(до $2m$ обновлений)* |

### +ы & -ы CBOW

> [!SUCCESS] Преимущества
> * Кратно быстрее Skip-gram за счёт замены $O(m \cdot k \cdot d)$ на $O((m + k) \cdot d)$.
> * Даёт сглаженные, устойчивые векторы для частотных слов и синтаксических аналогий при памяти $\Theta(|V| \cdot d)$.

> [!FAILURE] Недостатки и ограничения
> * Просадка качества на редких словах и малых корпусах из-за усреднения градиента по окну.
> * Игнорирует порядок внутри окна, не работает с OOV/опечатками и не различает омонимы.

---
