
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <windows.h>
#include <direct.h>

#include <cuda_runtime.h>
#include "cudss.h"

#include "sparse.h"
#include "order_nd.h"
#include "cpu_chol.h"
#include "viz.h"

/* ------------------------------------------------------------------ утилиты */

static double now_ms(void)
{
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER c;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&c);
    return c.QuadPart * 1000.0 / freq.QuadPart;
}

/* длина строки в СИМВОЛАХ (UTF-8), для выравнивания таблиц */
static int utf8_chars(const char *s)
{
    int len = 0;
    for (; *s; s++) if (((unsigned char)*s & 0xC0) != 0x80) len++;
    return len;
}

static void print_row(const char *label, double cpu_ms, double gpu_ms, int has_cpu)
{
    char v[64];
    printf("%s", label);
    int w = utf8_chars(label);
    for (; w < 30; w++) putchar(' ');
    if (has_cpu) {
        if (cpu_ms < 1000.0) sprintf(v, "%9.1f мс", cpu_ms);
        else sprintf(v, "%9.2f с ", cpu_ms / 1000.0);
    } else sprintf(v, "        —  ");
    printf("%s   ", v);
    if (gpu_ms < 1000.0) sprintf(v, "%9.1f мс", gpu_ms);
    else sprintf(v, "%9.2f с ", gpu_ms / 1000.0);
    printf("%s   ", v);
    if (has_cpu && gpu_ms > 0) {
        double sp = cpu_ms / gpu_ms;
        if (sp >= 100.0) sprintf(v, "%6.0f×", sp);
        else if (sp >= 10.0) sprintf(v, "%6.1f×", sp);
        else sprintf(v, "%6.2f×", sp);
        printf("%s", v);
    } else printf("     —  ");
    printf("\n");
}

static void print_rule(void) { printf("------------------------------------------------------------\n"); }

/* =========================================================================
 *  GPU: NVIDIA cuDSS (Direct Sparse Solver)
 *  Фазы вызываются ПО ОТДЕЛЬНОСТИ — так виден вклад каждого этапа.
 * ======================================================================= */

typedef struct {
    double   ms_reorder;    /* фаза 1: перестановка (METIS-подобный алгоритм)  */
    double   ms_symbolic;   /* фаза 2: символьное разложение                    */
    double   ms_factor;     /* фаза 3: численное разложение Холецкого           */
    double   ms_solve;      /* фаза 4: L y = b, Lᵀ x = y                       */
    long long nnz_lu;       /* ненулевых в факторе (по данным cuDSS)             */
    long long nsuper;       /* супер-панелей                                    */
    double   relres;        /* ||Ax - b|| / ||b||                               */
    double   maxerr;        /* max|x - x*| относительно точного решения         */
} GpuStats;

/* Решить SPD-систему через cuDSS.
   U — верхний треугольник A в CSR (MVIEW_UPPER), A — полная матрица (для
   невязки), b — правая часть, x_exact — точное решение (может быть NULL).
   perm_out — куда положить перестановку cuDSS (может быть NULL),
   x_out — буфер решения (может быть NULL). 0 — успех. */
static int cudss_run(const Csr *U, const Csr *A, const double *b,
                     const double *x_exact, GpuStats *st,
                     int *perm_out, double *x_out)
{
    int n = U->n, i, ok = 0;
    cudssHandle_t handle = NULL;
    cudssConfig_t config = NULL;
    cudssData_t   data   = NULL;
    cudssMatrix_t mA = NULL, mX = NULL, mB = NULL;
    int    *d_rp = NULL, *d_ci = NULL;
    double *d_v = NULL, *d_x = NULL, *d_b = NULL;
    double *x = (double *)malloc(sizeof(double) * n);
    cudaEvent_t ev0 = NULL, ev1 = NULL;
    size_t sw = 0;

#define CU(call, msg) do { \
        cudssStatus_t e_ = (call); \
        if (e_ != CUDSS_STATUS_SUCCESS) { \
            fprintf(stderr, "  cuDSS: сбой %s (статус %d)\n", msg, (int)e_); \
            goto done; } } while (0)
#define CC(call) do { \
        cudaError_t e_ = (call); \
        if (e_ != cudaSuccess) { \
            fprintf(stderr, "  CUDA: %s\n", cudaGetErrorString(e_)); \
            goto done; } } while (0)

    memset(st, 0, sizeof(*st));
    st->nnz_lu = -1; st->nsuper = -1;

    /* --- данные на GPU --- */
    CC(cudaMalloc(&d_rp, (size_t)(n + 1) * sizeof(int)));
    CC(cudaMalloc(&d_ci, (size_t)U->nnz * sizeof(int)));
    CC(cudaMalloc(&d_v,  (size_t)U->nnz * sizeof(double)));
    CC(cudaMalloc(&d_b,  (size_t)n * sizeof(double)));
    CC(cudaMalloc(&d_x,  (size_t)n * sizeof(double)));
    CC(cudaMemcpy(d_rp, U->rp, (size_t)(n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CC(cudaMemcpy(d_ci, U->ci, (size_t)U->nnz * sizeof(int), cudaMemcpyHostToDevice));
    CC(cudaMemcpy(d_v,  U->v,  (size_t)U->nnz * sizeof(double), cudaMemcpyHostToDevice));
    CC(cudaMemcpy(d_b, b, (size_t)n * sizeof(double), cudaMemcpyHostToDevice));

    /* --- объекты cuDSS --- */
    CU(cudssCreate(&handle), "cudssCreate");
    CU(cudssConfigCreate(&config), "cudssConfigCreate");
    CU(cudssDataCreate(handle, &data), "cudssDataCreate");
    {
        /* чистый Холецкий: без итерационного уточнения */
        int ir_nsteps = 0;
        CU(cudssConfigSet(config, CUDSS_CONFIG_IR_N_STEPS, &ir_nsteps, sizeof(ir_nsteps)),
           "config IR_N_STEPS=0");
    }
    CU(cudssMatrixCreateCsr(&mA, n, n, U->nnz, d_rp, NULL, d_ci, d_v,
                            CUDA_R_32I, CUDA_R_32I, CUDA_R_64F,
                            CUDSS_MTYPE_SPD, CUDSS_MVIEW_UPPER, CUDSS_BASE_ZERO),
       "MatrixCreateCsr(A)");
    CU(cudssMatrixCreateDn(&mB, n, 1, n, d_b, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR),
       "MatrixCreateDn(b)");
    CU(cudssMatrixCreateDn(&mX, n, 1, n, d_x, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR),
       "MatrixCreateDn(x)");
    CC(cudaEventCreate(&ev0));
    CC(cudaEventCreate(&ev1));

    /* --- четыре фазы по отдельности (хронометраж cudaEvent'ами) --- */
#define PHASE(ph, dst) do { \
        float ms_; \
        CC(cudaEventRecord(ev0, 0)); \
        CU(cudssExecute(handle, (ph), config, data, mA, mX, mB), #ph); \
        CC(cudaEventRecord(ev1, 0)); \
        CC(cudaEventSynchronize(ev1)); \
        CC(cudaEventElapsedTime(&ms_, ev0, ev1)); \
        (dst) = ms_; } while (0)

    PHASE(CUDSS_PHASE_REORDERING,             st->ms_reorder);
    PHASE(CUDSS_PHASE_SYMBOLIC_FACTORIZATION, st->ms_symbolic);
    PHASE(CUDSS_PHASE_FACTORIZATION,           st->ms_factor);
    PHASE(CUDSS_PHASE_SOLVE,                   st->ms_solve);

    /* --- статистика фактора (не критично, если не выйдет) --- */
    {
        /* заметка: cudssDataGet требует РОВНО sizeof(значения) байтов */
        long long nnz_lu = -1;
        if (cudssDataGet(handle, data, CUDSS_DATA_LU_NNZ, &nnz_lu, sizeof(nnz_lu), &sw)
                == CUDSS_STATUS_SUCCESS)
            st->nnz_lu = nnz_lu;
    }
    if (perm_out) {
        if (cudssDataGet(handle, data, CUDSS_DATA_PERM_REORDER_ROW,
                         perm_out, sizeof(int) * n, &sw) != CUDSS_STATUS_SUCCESS) {
            printf("  (cuDSS не отдал перестановку — подставлю тождественную)\n");
            for (i = 0; i < n; i++) perm_out[i] = i;
        }
    }

    CC(cudaMemcpy(x, d_x, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));

    /* --- невязка ||Ax-b||/||b|| и ошибка относительно точного решения --- */
    {
        double *r = (double *)malloc(sizeof(double) * n);
        double nb = 0.0, nr = 0.0;
        csr_matvec(A, x, r);
        for (i = 0; i < n; i++) {
            r[i] -= b[i];
            nb += b[i] * b[i];
            nr += r[i] * r[i];
        }
        st->relres = sqrt(nr / (nb > 0 ? nb : 1.0));
        free(r);
        if (x_exact) {
            double e = 0.0;
            for (i = 0; i < n; i++) {
                double d = fabs(x[i] - x_exact[i]);
                if (d > e) e = d;
            }
            st->maxerr = e;
        }
        if (x_out) memcpy(x_out, x, sizeof(double) * n);
    }
    ok = 1;

done:
    if (mA) cudssMatrixDestroy(mA);
    if (mX) cudssMatrixDestroy(mX);
    if (mB) cudssMatrixDestroy(mB);
    if (data)   cudssDataDestroy(handle, data);
    if (config) cudssConfigDestroy(config);
    if (handle) cudssDestroy(handle);
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_v);
    cudaFree(d_x); cudaFree(d_b);
    free(x);
    return ok ? 0 : -1;
#undef CU
#undef CC
#undef PHASE
}

/* =========================================================================
 *  CPU: наивный однопоточный разреженный Холецкий (эталон).
 *  Порядок — наш геометрический nested dissection.
 * ======================================================================= */

typedef struct {
    double   ms_order;      /* перестановка ND            */
    double   ms_symbolic;   /* etree + символьное разл.   */
    double   ms_factor;    /* численное разложение        */
    double   ms_solve;     /* две треугольные подстановки */
    long long nnz_l;
    long long flops;
    double   relres;
    double   maxerr;
} CpuStats;

static int cpu_solve(const Csr *A, const GridCoords *g, const int dims[3],
                     const double *b, const double *x_exact, CpuStats *st,
                     LPattern **L_out, int **parent_out, double *x_out,
                     int *perm_out)
{
    int n = A->n, i;
    int *perm = (int *)malloc(sizeof(int) * n);
    double t0 = now_ms();
    nd_order(n, g, dims, 32, perm);          /* 1) перестановка            */
    Csr *Ap = csr_permute(A, perm);
    st->ms_order = now_ms() - t0;

    t0 = now_ms();
    int *parent = etree_build(Ap);           /* 2) дерево исключений        */
    LPattern *L = symbolic_factor(Ap, parent);  /* 3) образец L           */
    st->ms_symbolic = now_ms() - t0;

    t0 = now_ms();
    double *Lx = numeric_factor(Ap, L, &st->flops);  /* 4) числа        */
    st->ms_factor = now_ms() - t0;
    st->nnz_l = L->nnz;

    t0 = now_ms();                          /* 5) подстановки              */
    double *bp = (double *)malloc(sizeof(double) * n);
    double *y  = (double *)malloc(sizeof(double) * n);
    double *zp = (double *)malloc(sizeof(double) * n);
    for (i = 0; i < n; i++) bp[i] = b[perm[i]];
    solve_ll(L, Lx, bp, y);                 /* L y = b(p)                  */
    solve_ltx(L, Lx, y, zp);                /* Lᵀ z = y                     */
    st->ms_solve = now_ms() - t0;

    /* zp записан в перенумерации: x[perm[i]] = zp[i] */
    double *x = (double *)malloc(sizeof(double) * n);
    for (i = 0; i < n; i++) x[perm[i]] = zp[i];

    /* невязка и ошибка */
    {
        double *r = (double *)malloc(sizeof(double) * n);
        double nb = 0.0, nr = 0.0;
        csr_matvec(A, x, r);
        for (i = 0; i < n; i++) {
            r[i] -= b[i];
            nb += b[i] * b[i];
            nr += r[i] * r[i];
        }
        st->relres = sqrt(nr / (nb > 0 ? nb : 1.0));
        free(r);
        if (x_exact) {
            double e = 0.0;
            for (i = 0; i < n; i++) {
                double d = fabs(x[i] - x_exact[i]);
                if (d > e) e = d;
            }
            st->maxerr = e;
        }
        if (x_out) memcpy(x_out, x, sizeof(double) * n);
    }

    if (L_out) *L_out = L; else lpattern_free(L);
    if (parent_out) *parent_out = parent; else free(parent);
    if (perm_out) memcpy(perm_out, perm, sizeof(int) * n); else {}
    free(Lx);   /* численные значения больше не нужны (рисункам нужен лишь образец) */

    free(x); free(bp); free(y); free(zp); free(perm); csr_free(Ap);
    return 0;
}

/* =========================================================================
 *  ЧАСТЬ 1. «Анатомия метода» на маленькой 2D-сетке.
 *  Один и тот же конвейер — с тремя разными перестановками:
 *    (а) никакой (естественная нумерация);
 *    (б) наш геометрический nested dissection;
 *    (в) перестановка, которую выбрал сам cuDSS (METIS-подобная).
 *  Для каждого порядка — точный образец L (плотный символьный анализ)
 *  и рисунок с подсветкой заполнения.
 * ======================================================================= */

/* Плотный (учебный) символьный анализ: где в L появятся ненулевые.
   Работает только для маленьких n — зато его невозможно испортить. */
static unsigned char *dense_symbolic(int n, const unsigned char *am)
{
    unsigned char *l = (unsigned char *)calloc((size_t)n * n, 1);
    int k, j, i;
    for (k = 0; k < n; k++) {
        for (i = k; i < n; i++) l[(size_t)i * n + k] = am[(size_t)i * n + k];
        for (j = 0; j < k; j++)
            if (l[(size_t)k * n + j])          /* L(k,j) != 0 */
                for (i = k + 1; i < n; i++)
                    if (l[(size_t)i * n + j]) l[(size_t)i * n + k] = 1;
    }
    return l;
}

static long long lmask_nnz(int n, const unsigned char *l)
{
    long long c = 0;
    int i, j;
    for (j = 0; j < n; j++)
        for (i = j; i < n; i++)
            c += l[(size_t)i * n + j];
    return c;
}

static void run_small(int m)
{
    int n = m * m, i;
    printf("\n");
    print_rule();
    printf("  ЧАСТЬ 1. Анатомия метода: 2D-Лапласиан %dx%d (n = %d)\n", m, m, n);
    print_rule();

    Csr *A = laplacian_2d(m);
    double *xt = (double *)malloc(sizeof(double) * n);   /* точное решение */
    double *b  = (double *)malloc(sizeof(double) * n);
    lcg_fill(xt, n, 42);
    csr_matvec(A, xt, b);
    printf("  A: n = %d, nnz = %lld (заполненность %.4f%%)\n",
           n, A->nnz, 100.0 * A->nnz / ((double)n * n));

    /* --- (б) наш nested dissection + CPU-конвейер на нём --- */
    GridCoords g = grid_coords_new(n);
    grid_coords_fill(&g, m, m, 1);
    int dims[3] = { m, m, 1 };

    /* --- CPU-конвейер на ND-порядке: дерево + образец L + решение --- */
    CpuStats cs;
    LPattern *L = NULL;
    int *parent = NULL;
    int *perm = (int *)malloc(sizeof(int) * n);
    double *x_cpu = (double *)malloc(sizeof(double) * n);
    memset(&cs, 0, sizeof(cs));
    cpu_solve(A, &g, dims, b, xt, &cs, &L, &parent, x_cpu, perm);
    int *rank = (int *)malloc(sizeof(int) * n);
    for (i = 0; i < n; i++) rank[perm[i]] = i;
    Csr *And = csr_permute(A, perm);       /* та же матрица, что разбирал CPU */
    printf("  [CPU] порядок+дерево+образец+разложение+решение: "
           "%.2f мс суммарно\n",
           cs.ms_order + cs.ms_symbolic + cs.ms_factor + cs.ms_solve);

    /* --- (в) cuDSS на той же системе: решение + его перестановка --- */
    Csr *U = csr_upper(A);
    GpuStats gs;
    int *perm_gpu = (int *)malloc(sizeof(int) * n);
    double *x_gpu = (double *)malloc(sizeof(double) * n);
    if (cudss_run(U, A, b, xt, &gs, perm_gpu, x_gpu) != 0) {
        printf("  [GPU] cuDSS не смог решить учебную систему, продолжаем без него\n");
        for (i = 0; i < n; i++) perm_gpu[i] = i;
        memset(&gs, 0, sizeof(gs));
        memset(x_gpu, 0, sizeof(double) * n);
    }
    Csr *Agpu = csr_permute(A, perm_gpu);

    /* --- образцы L для трёх порядков --- */
    unsigned char *am0 = mask_from_csr(A);        /* естественный порядок */
    unsigned char *lm0 = dense_symbolic(n, am0);
    unsigned char *am1 = mask_from_csr(And);       /* наш ND                */
    unsigned char *lm1 = mask_from_L(L);           /* образец из ereach     */
    unsigned char *lm1_ref = dense_symbolic(n, am1);
    unsigned char *am2 = mask_from_csr(Agpu);      /* порядок cuDSS         */
    unsigned char *lm2 = dense_symbolic(n, am2);

    /* супер-узлы в порядке cuDSS — для сравнения с нашим */
    {
        int *parent_g = etree_build(Agpu);
        LPattern *Lg = symbolic_factor(Agpu, parent_g);
        int *sup_g = (int *)malloc(sizeof(int) * n);
        int nsup_g = detect_supernodes(Lg, parent_g, sup_g);
        printf("  Супер-узлов в порядке cuDSS: %d (у нас: см. ниже)\n", nsup_g);
        lpattern_free(Lg); free(parent_g); free(sup_g);
    }

    long long nnz_nat = lmask_nnz(n, lm0);
    long long nnz_nd  = lmask_nnz(n, lm1);
    long long nnz_gpu = lmask_nnz(n, lm2);

    printf("\n");
    printf("  Заполнение L (сколько ненулевых появится при разложении):\n");
    printf("    порядок              nnz(L)            отношение к nnz(A)\n");
    printf("    естественный      %12lld          x%.1f\n", nnz_nat, (double)nnz_nat / A->nnz);
    printf("    nested dissection %12lld          x%.1f\n", nnz_nd, (double)nnz_nd / A->nnz);
    printf("    cuDSS (METIS-подобный) %7lld          x%.1f\n", nnz_gpu, (double)nnz_gpu / A->nnz);

    /* --- САМОПРОВЕРКИ (учебный код обязан доказывать свою честность) --- */
    printf("\n  Самопроверки:\n");
    {
        /* 1) дерево исключений (алгоритм Лю) == дерево, извлечённое из L */
        int k, bad = 0;
        for (k = 0; k < n; k++) {
            int from_L = -1;
            if (L->cp[k + 1] - L->cp[k] > 1) from_L = L->ci[L->cp[k] + 1];
            if (from_L != parent[k]) bad++;
        }
        printf("    etree (Лю) против etree (из образца L):  %s\n",
               bad ? "РАСХОЖДЕНИЕ!" : "совпадает");
        /* 2) ereach-символика == плотный символьный анализ */
        bad = 0;
        {
            int j, p;
            unsigned char *tmp = (unsigned char *)calloc((size_t)n, 1);
            for (j = 0; j < n && !bad; j++) {
                for (p = L->cp[j]; p < L->cp[j + 1]; p++)
                    tmp[L->ci[p]] = 1;
                for (i = j; i < n; i++)
                    if (tmp[i] != lm1_ref[(size_t)i * n + j]) { bad++; break; }
                for (p = L->cp[j]; p < L->cp[j + 1]; p++)
                    tmp[L->ci[p]] = 0;
            }
            free(tmp);
        }
        printf("    ereach-символика против плотной:        %s\n",
               bad ? "РАСХОЖДЕНИЕ!" : "совпадает");
        /* 3) числа: CPU и GPU решения против плотного эталона */
        double *Ld = dense_chol(A);
        double *xd = (double *)malloc(sizeof(double) * n);
        dense_solve(Ld, n, b, xd);
        double e1 = 0, e2 = 0, e3 = 0;
        for (i = 0; i < n; i++) {
            double d1 = fabs(x_cpu[i] - xd[i]); if (d1 > e1) e1 = d1;
            double d2 = fabs(x_gpu[i] - xd[i]); if (d2 > e2) e2 = d2;
            double d3 = fabs(x_cpu[i] - xt[i]);  if (d3 > e3) e3 = d3;
        }
        printf("    ||x_cpu  - x_плотный||inf = %.2e\n", e1);
        printf("    ||x_gpu  - x_плотный||inf = %.2e\n", e2);
        printf("    ||x_cpu  - x*||inf        = %.2e\n", e3);
        free(Ld); free(xd);
    }

    /* --- РИСУНКИ --- */
    char note[512];
    _mkdir("figs");

    sprintf(note, "5-точечный Лапласиан: nnz(A) = %lld, плотность %.2f%%. "
                  "Видна узкая «лента» вдоль диагонали.",
            A->nnz, 100.0 * A->nnz / ((double)n * n));
    fig_spy("figs/01_spy_A.svg",
            "Шаг 0. Разреженная SPD-матрица A",
            "2D-сетка, естественная нумерация узлов (строка за строкой)",
            n, am0, NULL, note);

    fig_order_map("figs/02_nd_map.svg",
            "Шаг 1а. Перестановка: как nested dissection режет сетку",
            "цвет клетки = позиция узла в новой нумерации (сначала — внутренние части)",
            m, rank);

    sprintf(note, "nnz(L) = %lld (заполнение x%.1f): внутри ленты под диагональю почти всё\n"
                  "стало ненулевым. Для 2D-сетки это O(m^3); в 3D без перестановки было бы O(n^2) —\n"
                  "прямые методы на больших задачах так не выживают.",
            nnz_nat, (double)nnz_nat / A->nnz);
    fig_spy("figs/03_fill_natural.svg",
            "Шаг 1б. Холецкий без перестановки",
            "символьное разложение при естественном (лексикографическом) порядке",
            n, am0, lm0, note);

    sprintf(note, "Сепараторы (средние линии) нумеруются последними: сначала исключаются\n"
                  "независимые половины домена, связи между ними почти не создают заполнения.");
    fig_spy("figs/04_spy_A_nd.svg",
            "Шаг 1в. Матрица после перестановки nested dissection",
            "тот же A, но строки/столбцы идут в порядке ND",
            n, am1, NULL, note);

    sprintf(note, "nnz(L) = %lld (всего x%.1f к nnz(A)). Синие — исходные ненулевые,\n"
                  "янтарные — заполнение, сгруппированное в «стрелки» вдоль сепараторов.",
            nnz_nd, (double)nnz_nd / A->nnz);
    fig_spy("figs/05_fill_nd.svg",
            "Шаг 1г. Холецкий с ND: заполнение под контролем",
            "символьное разложение после нашей перестановки",
            n, am1, lm1, note);

    sprintf(note, "nnz(L) = %lld. cuDSS сам строит перестановку на GPU-фазе REORDERING\n"
                  "(METIS-подобное вложенное рассечение).",
            nnz_gpu);
    fig_spy("figs/06_fill_cudss.svg",
            "Шаг 1д. Порядок, выбранный самим cuDSS",
            "символьное разложение после перестановки cuDSS",
            n, am2, lm2, note);

    /* панели и супер-узлы — на нашем ND-порядке */
    int *grp = (int *)malloc(sizeof(int) * n);
    int ngrp = detect_chains(parent, n, grp);
    int *sup_of = (int *)malloc(sizeof(int) * n);
    int nsup = detect_supernodes(L, parent, sup_of);
    printf("  Панелей (цепочек дерева): %d, строгих супер-узлов: %d при n = %d\n",
           ngrp, nsup, n);

    sprintf(note, "цвет узла = панель (цепочка parent[k]=k+1; тот же цвет у блоков на след. рисунке).");
    fig_etree("figs/07_etree.svg",
            "Шаг 2. Дерево исключений (elimination tree)",
            "узел = столбец L; поддеревья исключаются независимо — это карта параллелизма",
            n, parent, grp, ngrp, note);

    sprintf(note, "Панель = цепочка столбцов с parent[k]=k+1 (сепаратор-линия сетки — одна панель).\n"
                  "Столбцы панели имеют почти одинаковые строки, поэтому их объединяют в плотные\n"
                  "блоки, и вся работа превращается в вызовы BLAS: dpotrf, dsyrk, dtrsm, dgemm.\n"
                  "Ровно так устроен и cuDSS: плотные блоки считаются ядрами GPU (cuBLAS).");
    fig_blocks("figs/08_supernodes.svg",
            "Шаг 3. Панели и супер-узлы: от разреженности к плотным ядрам BLAS",
            "блочный портрет L; каждый цветной блок = один вызов BLAS",
            L, grp, ngrp, lm1, note);

    printf("\n  Рисунки этапов записаны в figs/01..08\n");

    /* уборка */
    csr_free(A); csr_free(And); csr_free(Agpu); csr_free(U);
    grid_coords_free(g);
    free(xt); free(b); free(perm); free(rank); free(perm_gpu);
    free(x_cpu); free(x_gpu);
    lpattern_free(L); free(parent); free(sup_of); free(grp);
    free(am0); free(lm0); free(am1); free(lm1); free(lm1_ref);
    free(am2); free(lm2);
}

/* =========================================================================
 *  ЧАСТЬ 2. Бенчмарк: 3D-Лапласиан m^3, GPU (cuDSS) против CPU.
 * ======================================================================= */

static void run_bench(int m, int with_cpu)
{
    int n = m * m * m, i;
    printf("\n");
    print_rule();
    printf("  ЧАСТЬ 2. Бенчмарк: 3D-Лапласиан %dx%dx%d (n = %d)\n", m, m, m, n);
    print_rule();

    Csr *A = laplacian_3d(m);
    Csr *U = csr_upper(A);
    double *xt = (double *)malloc(sizeof(double) * n);
    double *b  = (double *)malloc(sizeof(double) * n);
    lcg_fill(xt, n, 7);
    csr_matvec(A, xt, b);
    printf("  A: nnz = %lld (верхний треугольник: %lld)\n", A->nnz, U->nnz);

    GridCoords g = grid_coords_new(n);
    grid_coords_fill(&g, m, m, m);
    int dims[3] = { m, m, m };

    CpuStats cs;
    memset(&cs, 0, sizeof(cs));
    int cpu_done = 0;
    if (with_cpu) {
        printf("  [CPU] наивный однопоточный Холецкий (наш код)...\n");
        cpu_solve(A, &g, dims, b, xt, &cs, NULL, NULL, NULL, NULL);
        cpu_done = 1;
    }

    printf("  [GPU] cuDSS: четыре фазы по отдельности...\n");
    GpuStats gs;
    if (cudss_run(U, A, b, xt, &gs, NULL, NULL) != 0) {
        printf("  [GPU] cuDSS завершился ошибкой\n");
        csr_free(A); csr_free(U); grid_coords_free(g);
        free(xt); free(b);
        return;
    }

    printf("\n");
    printf("  %-28s %12s   %12s   %s\n", "Этап", "CPU", "GPU (cuDSS)", "ускорение");
    print_row("Перестановка",        cs.ms_order,    gs.ms_reorder,  cpu_done);
    print_row("Дерево + символьное", cs.ms_symbolic, gs.ms_symbolic, cpu_done);
    print_row("Холецкий (числа)",    cs.ms_factor,   gs.ms_factor,   cpu_done);
    print_row("Решение (L, Lᵀ)",      cs.ms_solve,    gs.ms_solve,    cpu_done);
    printf("  %-28s\n", "----------------------------------------");
    print_row("ИТОГО",
              cs.ms_order + cs.ms_symbolic + cs.ms_factor + cs.ms_solve,
              gs.ms_reorder + gs.ms_symbolic + gs.ms_factor + gs.ms_solve,
              cpu_done);

    printf("\n");
    if (cpu_done)
        printf("  nnz(L): CPU = %lld, GPU = %lld (заполнение x%.1f и x%.1f)\n",
               cs.nnz_l, gs.nnz_lu, (double)cs.nnz_l / A->nnz,
               gs.nnz_lu > 0 ? (double)gs.nnz_lu / A->nnz : 0.0);
    else
        printf("  nnz(L): GPU = %lld (заполнение x%.1f)\n",
               gs.nnz_lu, gs.nnz_lu > 0 ? (double)gs.nnz_lu / A->nnz : 0.0);
    if (gs.nsuper > 999999)   /* зарезервировано: сейчас не используется */
        printf("  супер-панелей у cuDSS: %lld\n", gs.nsuper);
    if (cpu_done)
        printf("  производительность CPU-разложения: %.2f GFlop/s "
               "(%lld операций)\n",
               cs.flops / (cs.ms_factor * 1e6), cs.flops);
    printf("  невязка:  CPU %.2e   GPU %.2e\n", cs.relres, gs.relres);
    printf("  ошибка:   CPU %.2e   GPU %.2e\n", cs.maxerr, gs.maxerr);

    /* рисунок и протокол */
    {
        const char *labels[5] = {
            "Перестановка", "Дерево + символьное", "Холецкий (числа)",
            "Решение (L, Lᵀ)", "ИТОГО"
        };
        double c[5], g_[5];
        c[0] = cs.ms_order; c[1] = cs.ms_symbolic; c[2] = cs.ms_factor;
        c[3] = cs.ms_solve;
        c[4] = c[0] + c[1] + c[2] + c[3];
        g_[0] = gs.ms_reorder; g_[1] = gs.ms_symbolic; g_[2] = gs.ms_factor;
        g_[3] = gs.ms_solve;
        g_[4] = g_[0] + g_[1] + g_[2] + g_[3];
        char title[128], sub[256], figpath[128];
        sprintf(figpath, "figs/09_cpu_vs_gpu_m%d.svg", m);
        sprintf(title, "Разреженный Холецкий: CPU против GPU (cuDSS)");
        sprintf(sub, "3D-Лапласиан %dx%dx%d: n = %d, nnz = %lld, double",
                m, m, m, n, A->nnz);
        fig_bars(figpath, title, sub, 5, labels,
                 c, g_, cpu_done);
    }
    {
        FILE *f = fopen("results.txt", "a");
        if (f) {
            fprintf(f, "m=%d n=%d nnz=%lld | CPU(order,tree,fact,solve)=%.2f,%.2f,%.2f,%.2f | "
                       "GPU=%.2f,%.2f,%.2f,%.2f | nnzL_cpu=%lld nnzL_gpu=%lld | "
                       "res_cpu=%.2e res_gpu=%.2e\n",
                    m, n, A->nnz,
                    cs.ms_order, cs.ms_symbolic, cs.ms_factor, cs.ms_solve,
                    gs.ms_reorder, gs.ms_symbolic, gs.ms_factor, gs.ms_solve,
                    cs.nnz_l, gs.nnz_lu, cs.relres, gs.relres);
            fclose(f);
        }
    }

    printf("\n  Диаграмма сравнения: figs/09_cpu_vs_gpu_m%d.svg; протокол: results.txt\n", m);

    csr_free(A); csr_free(U); grid_coords_free(g);
    free(xt); free(b);
}

/* ========================================================================= */

int main(int argc, char **argv)
{
    SetConsoleOutputCP(65001);
    setvbuf(stdout, NULL, _IONBF, 0);   /* живой вывод без буферизации */

    int m = 32, with_cpu = 1, i;
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gpu-only")) with_cpu = 0;
        else if (atoi(argv[i]) >= 8) m = atoi(argv[i]);
    }

    struct cudaDeviceProp prop;
    memset(&prop, 0, sizeof(prop));
    cudaGetDeviceProperties(&prop, 0);
    printf("====================================================================\n");
    printf("  РАЗРЕЖЕННЫЙ ХОЛЕЦКИЙ НА GPU — NVIDIA cuDSS (Direct Sparse Solver)\n");
    printf("  учебный пример: SPD-матрица, перестановка, дерево, BLAS, бенчмарк\n");
    printf("====================================================================\n");
    printf("  GPU: %s, SM %d шт., %.0f МБ, capability %d.%d\n",
           prop.name, prop.multiProcessorCount,
           prop.totalGlobalMem / (1024.0 * 1024.0), prop.major, prop.minor);
    if (prop.major < 5) printf("  (внимание: старый GPU — cuDSS может работать медленно)\n");

    _mkdir("figs");

    run_small(20);          /* часть 1: картинки и самопроверки             */
    run_bench(m, with_cpu); /* часть 2: 3D-бенчмарк CPU против GPU          */

    printf("\n  Готово. Откройте figs/*.svg в браузере и README.md.\n");
    return 0;
}

