Как следует из анализа [[BPTT]], в базовой рекуррентной сети произведение якобианов при $\gamma \|W_{hh}\|_2 < 1$ экспоненциально затухает, и ни клиппинг, ни усечённое обратное распространение не способны пронести градиент через десятки шагов. Чтобы устранить саму причину затухания, архитектура LSTM разделяет память на два канала: долговременное состояние ячейки $c_t$, обновляемое аддитивно без плотных матричных умножений, и рабочее скрытое состояние $h_t$, регулируемое обучаемыми вентилями.

> [!tip] Главная идея LSTM
> Вдоль конвейера состояния ячейки $c_t$ информация переносится сложением и управляется тремя мягкими заслонками: что забыть из прошлого, что записать из текущего входа и какую часть памяти выдать наружу.

### Основные определения и архитектура

Пусть задана входная последовательность $\{x_t\}_{t=1}^{T}$, $\forall t \in \overline{1, T} \ : \ x_t \in \mathbb{R}^{d_x}$, и размерность памяти $d_h \in \mathbb{N}$. При начальных значениях $c_0 = \mathbf{0}$, $h_0 = \mathbf{0}$ ячейка поддерживает пару векторов $(c_t, h_t) \in \mathbb{R}^{d_h} \times \mathbb{R}^{d_h}$. Обозначим через $\sigma(z) = \frac{1}{1 + e^{-z}}$ покоординатную сигмоиду, а через $\odot$ произведение Адамара (покоординатно).

==Опр.== **Долгая краткосрочная память** (LSTM) - вентильная рекуррентная ячейка с входными матрицами $W_f, W_i, W_g, W_o \in \mathrm{Mat}_{d_h \times d_x}(\mathbb{R})$, рекуррентными матрицами $U_f, U_i, U_g, U_o \in \mathrm{Mat}_{d_h \times d_h}(\mathbb{R})$ и смещениями $b_f, b_i, b_g, b_o \in \mathbb{R}^{d_h}$, задаваемая $\forall t \in \overline{1, T}$ системой:
- **вентиль забывания** $f_t \in (0, 1)^{d_h}$, определяющий долю сохранения прошлой памяти $c_{t-1}$:$$f_t = \sigma\left(W_f x_t + U_f h_{t-1} + b_f\right)$$
- **вентиль входа** $i_t \in (0, 1)^{d_h}$ и **кандидат обновления** $g_t \in (-1, 1)^{d_h}$:$$i_t = \sigma\left(W_i x_t + U_i h_{t-1} + b_i\right), \qquad g_t = \tanh\left(W_g x_t + U_g h_{t-1} + b_g\right)$$
- **состояние ячейки** $c_t \in \mathbb{R}^{d_h}$ (аддитивный конвейер ошибки):$$c_t = f_t \odot c_{t-1} + i_t \odot g_t$$
- **вентиль выхода** $o_t \in (0, 1)^{d_h}$ и **скрытое состояние** $h_t \in (-1, 1)^{d_h}$:$$o_t = \sigma\left(W_o x_t + U_o h_{t-1} + b_o\right), \qquad h_t = o_t \odot \tanh(c_t)$$
```mermaid
flowchart LR
    Cprev["c_{t-1}"] --> MulF(("⊙"))
    F["f_t (σ)"] --> MulF
    MulF --> AddC(("+"))
    I["i_t (σ)"] --> MulIG(("⊙"))
    G["g_t (tanh)"] --> MulIG
    MulIG --> AddC
    AddC --> Ccur["c_t"]
    Ccur --> TanhC["tanh"]
    TanhC --> MulO(("⊙"))
    O["o_t (σ)"] --> MulO
    MulO --> Hcur["h_t"]
```

#### Родственные модификации

- **Peephole LSTM:** вентили получают прямой доступ к содержимому ячейки через диагональные векторы $p_f, p_i, p_o$ (слагаемые $p_f \odot c_{t-1}$, $p_i \odot c_{t-1}$, $p_o \odot c_t$).
- **Связанные вентили:** ограничение $i_t = \mathbf{1} - f_t$, при котором запись нового жёстко уравновешивает стирание старого.

> [!info] Разделение ролей активаций и связь с остаточными сетями
> Вентили $f_t, i_t, o_t$ используют $\sigma \in (0, 1)$, выступая мягкими заслонками, а кандидат $g_t$ использует $\tanh \in (-1, 1)$, чтобы память $c_t$ могла как расти, так и убывать. Само уравнение $c_t = f_t \odot c_{t-1} + i_t \odot g_t$ выступает вентильной остаточной связью во времени.

> [!warning] Практические особенности обучения LSTM
> - **Нулевой сдвиг $b_f = 0$:** при малых стартовых весах $f_t \approx \sigma(0) = 0.5$, и уже на $20$ шагах сигнал ослабляется в $0.5^{20} \approx 10^{-6}$ раз; на практике $b_f$ инициализируют в интервале $[1, 2]$.
> - **Взрыв градиентов и рост $c_t$:** аддитивная магистраль решает затухание вдоль $c_t$, но не отменяет нормовый клиппинг градиентов; при этом $c_t$ не ограничен $\tanh$ внутри рекурсии и может уходить в зону насыщения $\tanh(c_t)$.

![[NLP_LSTM_forget_bias.png]]

### Алгоритм векторизованного прямого прохода LSTM

В реализациях на GPU четыре матричных умножения объединяются в одно блочное умножение с матрицами $W_{\text{all}} = [W_f^\top, W_i^\top, W_g^\top, W_o^\top]^\top \in \mathrm{Mat}_{4 d_h \times d_x}(\mathbb{R})$, $U_{\text{all}} \in \mathrm{Mat}_{4 d_h \times d_h}(\mathbb{R})$ и $b_{\text{all}} \in \mathbb{R}^{4 d_h}$.

Вход: матрица входов $X \in \mathrm{Mat}_{d_x \times T}(\mathbb{R})$, начальные состояния $(c_0, h_0)$, параметры $(W_{\text{all}}, U_{\text{all}}, b_{\text{all}})$.

Выход: последовательности состояний $\{(c_t, h_t)\}_{t=1}^{T}$ и кэш промежуточных тензоров для обратного прохода.

1. Предвычислить входные проекции для всех шагов одновременно: $X_{\text{proj}} \leftarrow W_{\text{all}} X \in \mathrm{Mat}_{4 d_h \times T}(\mathbb{R})$.
2. Для $t = 1, \dots, T$:
	1. Вычислить вектор предактиваций $a_t \leftarrow (X_{\text{proj}})_{:, t} + U_{\text{all}} h_{t-1} + b_{\text{all}}$.
	2. Разбить $a_t$ на четыре блока длины $d_h$: $(a_{f, t}, a_{i, t}, a_{g, t}, a_{o, t}) \leftarrow \operatorname{split}_4(a_t)$.
	3. Вычислить $f_t \leftarrow \sigma(a_{f, t})$.
	4. Вычислить $i_t \leftarrow \sigma(a_{i, t})$.
	5. Вычислить $g_t \leftarrow \tanh(a_{g, t})$.
	6. Вычислить $o_t \leftarrow \sigma(a_{o, t})$.
	7. Обновить состояние ячейки $c_t \leftarrow f_t \odot c_{t-1} + i_t \odot g_t$.
	8. Вычислить $\tau_t \leftarrow \tanh(c_t)$.
	9. Вычислить $h_t \leftarrow o_t \odot \tau_t$.
	10. Сохранить $(f_t, i_t, g_t, o_t, c_t, \tau_t, h_t)$ в кэш.
3. Вернуть $\{(c_t, h_t)\}_{t=1}^{T}$ и кэш.

### Алгоритм обратного прохода BPTT через ячейку LSTM

Вход: кэш шага $t$, векторы $(c_{t-1}, h_{t-1}, x_t)$, локальный градиент выхода $g_{h, t}^{\text{out}} = \frac{\partial \mathcal{L}_t}{\partial h_t}$, градиенты из будущего $(\delta h_{\text{next}}, \delta c_{\text{next}})$.

Выход: приращения градиентов параметров $(\Delta W_{\text{all}}, \Delta U_{\text{all}}, \Delta b_{\text{all}})$ и векторы $(\delta h_{\text{prev}}, \delta c_{\text{prev}})$ для шага $t - 1$.

1. Собрать полный градиент по скрытому состоянию $\delta h_t \leftarrow g_{h, t}^{\text{out}} + \delta h_{\text{next}}$.
2. Собрать полный градиент по состоянию ячейки $\delta c_t \leftarrow \delta h_t \odot o_t \odot (\mathbf{1} - \tau_t^2) + \delta c_{\text{next}}$.
3. Вычислить $\delta a_{o, t} \leftarrow \delta h_t \odot \tau_t \odot o_t \odot (\mathbf{1} - o_t)$.
4. Вычислить $\delta a_{f, t} \leftarrow \delta c_t \odot c_{t-1} \odot f_t \odot (\mathbf{1} - f_t)$.
5. Вычислить $\delta a_{i, t} \leftarrow \delta c_t \odot g_t \odot i_t \odot (\mathbf{1} - i_t)$.
6. Вычислить $\delta a_{g, t} \leftarrow \delta c_t \odot i_t \odot (\mathbf{1} - g_t^2)$.
7. Склеить $\delta a_t \leftarrow [\delta a_{f, t} \,;\, \delta a_{i, t} \,;\, \delta a_{g, t} \,;\, \delta a_{o, t}] \in \mathbb{R}^{4 d_h}$.
8. Накопить $\Delta W_{\text{all}} \leftarrow \Delta W_{\text{all}} + \delta a_t x_t^\top$.
9. Накопить $\Delta U_{\text{all}} \leftarrow \Delta U_{\text{all}} + \delta a_t h_{t-1}^\top$.
10. Накопить $\Delta b_{\text{all}} \leftarrow \Delta b_{\text{all}} + \delta a_t$.
11. Передать назад $\delta h_{\text{prev}} \leftarrow U_{\text{all}}^\top \delta a_t$.
12. Передать назад $\delta c_{\text{prev}} \leftarrow \delta c_t \odot f_t$.

### Ограниченность $h_t$, линейный рост $c_t$ и порог инициализации $b_f$

Пусть $c_0 = \mathbf{0}$. Тогда:
- $\forall t \in \mathbb{N} \ : \ \|h_t\|_\infty < 1$ и $\|c_t\|_\infty < t$;
- если $\exists \overline{f} \in (0, 1)$, т.ч. $\forall j \in \overline{1, t} \ : \ \|f_j\|_\infty \le \overline{f}$, то:$$\|c_t\|_\infty < \frac{1 - \overline{f}^t}{1 - \overline{f}} < \frac{1}{1 - \overline{f}}$$
- при малых стартовых весах ($f_{j, m} = \sigma(b_f)$ для скалярного $b_f \in \mathbb{R}$) условие сохранения не менее доли $\alpha \in (0, 1)$ градиента вдоль конвейера на горизонте $L \in \mathbb{N}$ ($\sigma(b_f)^L \ge \alpha$) равносильно:$$b_f \ge \log\left(\frac{\alpha^{1/L}}{1 - \alpha^{1/L}}\right)$$
#### Доказательство

1. **Оценки на $h_t$ и $c_t$.**
	1. Так как $\forall z \in \mathbb{R} \ : \ \sigma(z) \in (0, 1)$ и $|\tanh(z)| < 1$, $\forall m \in \overline{1, d_h}$ выполнено $|h_{t, m}| = o_{t, m} |\tanh(c_{t, m})| < 1$.
	2. По неравенству $\triangle$-ка и $|i_{t, m} g_{t, m}| < 1$ получаем $|c_{t, m}| \le f_{t, m} |c_{t-1, m}| + |i_{t, m}||g_{t, m}| < f_{t, m} |c_{t-1, m}| + 1$.
	3. При $f_{t, m} < 1$ индукцией от $c_0 = \mathbf{0}$ следует $|c_{t, m}| < t$.
	4. При $f_{j, m} \le \overline{f} < 1$ индукцией получаем $|c_{t, m}| < \sum\limits_{s=0}^{t-1} \overline{f}^s = \frac{1 - \overline{f}^t}{1 - \overline{f}} < \frac{1}{1 - \overline{f}}$.
2. **Порог на сдвиг $b_f$.**
	1. На горизонте $L$ коэффициент передачи равен $\sigma(b_f)^L$.
	2. Преобразуем неравенство:$$\sigma(b_f)^L \ge \alpha \iff \frac{1}{1 + e^{-b_f}} \ge \alpha^{1/L} \iff e^{-b_f} \le \frac{1 - \alpha^{1/L}}{\alpha^{1/L}}$$
	3. Обращая обе положительные части и логарифмируя, получаем $b_f \ge \log\left(\frac{\alpha^{1/L}}{1 - \alpha^{1/L}}\right)$.
	4. Например, при $L = 10$ и $\alpha = e^{-1}$ требуется $b_f \ge \log\frac{e^{-0.1}}{1 - e^{-0.1}} \approx 2.25$, тогда как при $b_f = 0$ сохраняется лишь $0.5^{10} \approx 9.8 \cdot 10^{-4}$. $\square$

При обучении полным BPTT память активаций LSTM составляет $\Theta(L B T d_h)$ (кэшируются $7$ векторов на шаг), а при чанковом TBPTT с окном $k$ снижается до $\Theta(L B k d_h)$.

> [!success] Достоинства
> - Аддитивное состояние ячейки $c_t$ подавляет экспоненциальное затухание градиентов на дистанциях в десятки и сотни шагов.
> - Линейное время $O(T)$ и константная память на потоковом инференсе делают LSTM практичной для временных рядов, аудио и встроенных систем.

> [!failure] Ограничения
> - Последовательная глубина $\Theta(T)$ не позволяет распараллеливать обучение по оси времени.
> - Фиксированная размерность $c_t$ ограничивает точность адресации далёких деталей по сравнению с механизмом внимания.
> - Число параметров и операций на шаг в $4$ раза выше, чем у базовой RNN.

---
