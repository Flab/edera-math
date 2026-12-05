//
// Created by Fabio Gagliardi on 12/5/2026.
//
// benchmarks of the deep learning code on the GPU
//
//   build:  cmake -B build -DCMAKE_CXX_COMPILER=clang++ -DEML_BUILD_DL=ON -DEML_BUILD_BENCHMARKS=ON -DAdaptiveCpp_DIR=...
//           cmake --build build --target eml_dl_bench
//   run:    ./build/benchmarks/eml_dl_bench                 every section
//           ./build/benchmarks/eml_dl_bench matmul conv     only these sections
//           (EML_DEVICE=cuda|ocl chooses the GPU)
//
//   sections: launch, matmul, broadcast, optim, mlp, conv
//
//   every measure is the best of some rounds. the first run of a binary compiles the kernels (JIT): run it twice.
//   a hot GPU slows down by itself (thermal throttling): before comparing two numbers check the clocks, for
//   NVIDIA:  nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,clocks_throttle_reasons.active --format=csv
//

#include <eml/dl.h>

#include <cstdio>
#include <cstring>
#include <ctime>

using namespace eml::dl;


/// seconds from a fixed point (monotonic clock)
static double now()
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return double(ts.tv_sec) + 1e-9 * double(ts.tv_nsec);
}//()


/// the best time of _rounds rounds of _reps calls of _f, in seconds per call (waits for the GPU at the end of a round)
template<typename F> static double best_of(int _rounds, int _reps, F _f)
{
    const context_ptr &ctx = default_context();
    double best = 1e30;
    for (int r = 0; r < _rounds; ++r) {
        ctx->wait();
        double t0 = now();
        for (int i = 0; i < _reps; ++i)
            _f();
        ctx->wait();
        best = min_of(best, (now() - t0) / _reps);
    }//-
    return best;
}//()




//======================================================================================================================
//----SECTIONS
//======================================================================================================================

/// the cost of one small element-wise kernel: submission on the host, and until it is done
static void bench_launch()
{
    std::printf("\n== launch: one element-wise kernel on 64 floats, no autograd\n");
    tensorf a = tensorf::ones({64});
    const int n = 5000;
    double host = 1e30, all = 1e30;
    for (int r = 0; r < 3; ++r) {
        default_context()->wait();
        double t0 = now();
        for (int i = 0; i < n; ++i)
            a = a * 1.0001f;
        double t1 = now();
        default_context()->wait();
        host = min_of(host, (t1 - t0) / n);
        all  = min_of(all, (now() - t0) / n);
    }//-
    std::printf("host submit %6.2f us, until done %6.2f us per kernel\n", host * 1e6, all * 1e6);
}//()


/// matmul: time and TFLOPS for some shapes (the layers of the MLP, their gradients, squares)
static void bench_matmul()
{
    std::printf("\n== matmul: (M, K) @ (K, N)\n");
    const int64_t shapes[][3] = {{512, 784, 512}, {512, 512, 512}, {512, 512, 10}, {10, 512, 784}, {512, 10, 512},
                                 {64, 64, 64}, {1024, 1024, 1024}, {2048, 2048, 2048}};
    for (const auto &s : shapes) {
        const int64_t M = s[0], K = s[1], N = s[2];
        tensorf a = tensorf::uniform({M, K}, -1.f, 1.f, 1);
        tensorf b = tensorf::uniform({K, N}, -1.f, 1.f, 2);
        tensorf bt = tensorf::uniform({N, K}, -1.f, 1.f, 3);
        const int reps = int(max_of(int64_t(5), int64_t(2e10 / double(M * N * K))));
        const double t  = best_of(5, reps, [&]{ tensorf c = matmul(a, b); });
        const double tt = best_of(5, reps, [&]{ tensorf c = matmul(a, bt.t()); });     // as in Linear
        const double flops = 2.0 * double(M) * double(N) * double(K);
        std::printf("%5lld x %5lld x %5lld   %9.1f us  %5.2f TFLOPS   B transposed %9.1f us  %5.2f TFLOPS\n",
                    (long long)M, (long long)K, (long long)N, t * 1e6, flops / t * 1e-12, tt * 1e6, flops / tt * 1e-12);
    }//-
}//()


/// element-wise with broadcasting: the bias of a layer, a transposed operand
static void bench_broadcast()
{
    std::printf("\n== broadcast: element-wise kernels on strided operands\n");
    for (int64_t n : {int64_t(512), int64_t(2048)}) {
        tensorf x = tensorf::uniform({n, n}, -1.f, 1.f, 1);
        tensorf bias = tensorf::uniform({n}, -1.f, 1.f, 2);
        tensorf col = tensorf::uniform({n, 1}, -1.f, 1.f, 3);
        const double bytes = 2.0 * double(n * n) * sizeof(float);          // one read and one write
        const double t_c = best_of(5, 100, [&]{ tensorf y = x + x; });
        const double t_b = best_of(5, 100, [&]{ tensorf y = x + bias; });
        const double t_k = best_of(5, 100, [&]{ tensorf y = x + col; });
        const double t_t = best_of(5, 100, [&]{ tensorf y = x.t() * 2.f; });
        std::printf("%4lld x %4lld   contiguous %7.1f us   + bias row %7.1f us (%4.0f GB/s)   + column %7.1f us   transposed %7.1f us\n",
                    (long long)n, (long long)n, t_c * 1e6, t_b * 1e6, bytes / t_b * 1e-9, t_k * 1e6, t_t * 1e6);
    }//-
}//()


/// an optimizer step alone (gradients already there): one fused kernel for all the parameters
static void bench_optim()
{
    std::printf("\n== optim: Adam step, gradients already computed\n");
    const int64_t cases[][2] = {{6, 100000}, {60, 4096}, {200, 512}};
    for (const auto &c : cases) {
        const int64_t P = c[0], n = c[1];
        array_t<varf> ps = make_array<varf>(size_t(P));
        for (int64_t i = 0; i < P; ++i)
            ps.push_expand(varf{tensorf::uniform({n}, -1.f, 1.f, uint64_t(i)), true});
        Adam<float> opt{ps, 1e-3f};
        tensorf g = tensorf::ones({n});
        const double t = best_of(5, 200, [&]{
            for (varf &p : ps)
                p.node()->grad = g;
            opt.step();
        });
        std::printf("%4lld parameters of %6lld   step %7.1f us\n", (long long)P, (long long)n, t * 1e6);
    }//-
}//()


/// where the time of one training step goes: host time of every phase, then the wait for the GPU
template<typename F> static void report_steps(const char *_title, int _steps, F _step)
{
    for (int i = 0; i < 30; ++i)                // JIT and caches warm
        _step(nullptr);
    default_context()->wait();

    double best = 1e30, ph_best[4] = {};
    for (int r = 0; r < 3; ++r) {
        double ph[4] = {};
        double t0 = now();
        for (int i = 0; i < _steps; ++i)
            _step(ph);
        double t = (now() - t0) / _steps;
        if (t < best) {
            best = t;
            for (int k = 0; k < 4; ++k)
                ph_best[k] = ph[k] / _steps;
        }
    }//-
    std::printf("\n== %s, %d steps\n", _title, _steps);
    std::printf("step              %8.3f ms\n", best * 1e3);
    std::printf("  forward  (host) %8.3f ms\n", ph_best[0] * 1e3);
    std::printf("  backward (host) %8.3f ms\n", ph_best[1] * 1e3);
    std::printf("  optimizer(host) %8.3f ms\n", ph_best[2] * 1e3);
    std::printf("  wait GPU (item) %8.3f ms\n", ph_best[3] * 1e3);
}//()


/// one training step of a network: forward, backward, optimizer, loss.item() (waits). _ph gets the times
template<typename Net> static void train_step(Net &_net, Adam<float> &_opt, const tensorf &_x, const tensor<int64_t> &_y,
                                              double *_ph)
{
    double t0 = now();
    _opt.zero_grad();
    varf loss = cross_entropy(_net(varf{_x}), _y);
    double t1 = now();
    loss.backward();
    double t2 = now();
    _opt.step();
    double t3 = now();
    (void)loss.item();
    double t4 = now();
    if (_ph) {
        _ph[0] += t1 - t0;
        _ph[1] += t2 - t1;
        _ph[2] += t3 - t2;
        _ph[3] += t4 - t3;
    }
}//()


static tensor<int64_t> labels(int64_t _batch, int64_t _classes)
{
    array_t<int64_t> lab = make_array<int64_t>(size_t(_batch));
    for (int64_t i = 0; i < _batch; ++i)
        lab.push(i % _classes);
    return tensor<int64_t>::from_host(lab, {_batch});
}//()


/// MLP training steps: the one of examples/mlp.cpp (limited by the host) and a bigger one (by the GPU)
static void bench_mlp()
{
    const int64_t cases[][4] = {{64, 2, 64, 3}, {512, 784, 512, 10}};      // batch, in, hidden, classes
    const int steps[] = {500, 300};
    for (int c = 0; c < 2; ++c) {
        const int64_t batch = cases[c][0], in = cases[c][1], hidden = cases[c][2], classes = cases[c][3];
        manual_seed(1);
        Sequential<float> net;
        net.emplace<Linear<float>>(in, hidden);
        net.emplace<ReLU<float>>();
        net.emplace<Linear<float>>(hidden, hidden);
        net.emplace<ReLU<float>>();
        net.emplace<Linear<float>>(hidden, classes);
        Adam<float> opt{net.parameters(), 1e-3f};
        tensorf x = tensorf::normal({batch, in}, 0.f, 1.f, 3);
        tensor<int64_t> y = labels(batch, classes);

        string_t title = format("mlp: batch %lld, %lld-%lld-%lld-%lld", (long long)batch, (long long)in,
                                (long long)hidden, (long long)hidden, (long long)classes);
        report_steps(title.c_str(), steps[c], [&](double *_ph){ train_step(net, opt, x, y, _ph); });
    }//-
}//()


/// a small CNN on 28x28 images: convolutions, batch norm, max pooling (im2col, col2im and the pooling kernels)
static void bench_conv()
{
    const int64_t batch = 128, classes = 10;
    manual_seed(1);
    Sequential<float> net;
    net.emplace<Conv2d<float>>(1, 32, 3, 1, 1);
    net.emplace<BatchNorm<float>>(32);
    net.emplace<ReLU<float>>();
    net.emplace<MaxPool2d<float>>(2);
    net.emplace<Conv2d<float>>(32, 64, 3, 1, 1);
    net.emplace<BatchNorm<float>>(64);
    net.emplace<ReLU<float>>();
    net.emplace<MaxPool2d<float>>(2);
    net.emplace<GlobalAvgPool2d<float>>();
    net.emplace<Linear<float>>(64, classes);
    Adam<float> opt{net.parameters(), 1e-3f};
    tensorf x = tensorf::normal({batch, 1, 28, 28}, 0.f, 1.f, 3);
    tensor<int64_t> y = labels(batch, classes);

    report_steps("conv: batch 128, 1x28x28, conv 32 - bn - pool - conv 64 - bn - pool - gap - linear", 100,
                 [&](double *_ph){ train_step(net, opt, x, y, _ph); });
}//()




//======================================================================================================================
//----MAIN
//======================================================================================================================

int main(int _argc, char **_argv)
{
    struct section { const char *name; void (*run)(); };
    const section sections[] = {{"launch", bench_launch}, {"matmul", bench_matmul}, {"broadcast", bench_broadcast},
                                {"optim", bench_optim}, {"mlp", bench_mlp}, {"conv", bench_conv}};

    for (int a = 1; a < _argc; ++a) {
        bool known = false;
        for (const section &s : sections)
            known |= std::strcmp(_argv[a], s.name) == 0;
        if (!known) {
            std::fprintf(stderr, "unknown section '%s'; sections: launch matmul broadcast optim mlp conv\n", _argv[a]);
            return 1;
        }
    }//-

    std::printf("device: %s\n", default_context()->name().c_str());
    for (const section &s : sections) {
        bool chosen = _argc == 1;
        for (int a = 1; a < _argc; ++a)
            chosen |= std::strcmp(_argv[a], s.name) == 0;
        if (chosen)
            s.run();
    }//-
    return 0;
}//()
