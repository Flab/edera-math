//
// Created by Fabio Gagliardi on 12/4/2026.
//
// end-to-end example: a small MLP learns to separate three spirals, on the GPU
//
//   build:  cmake -B build -DCMAKE_CXX_COMPILER=clang++ -DEML_BUILD_DL=ON -DAdaptiveCpp_DIR=...
//           cmake --build build --target eml_mlp_example
//   run:    ./build/examples/eml_mlp_example          (EML_DEVICE=cuda|ocl chooses the GPU)
//

#include <eml/dl.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>

using namespace eml::dl;


/// seconds from a fixed point (monotonic clock)
static double now()
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return double(ts.tv_sec) + 1e-9 * double(ts.tv_nsec);
}//()


/// three spirals of points in 2D, with some noise: the class is the spiral
static dataset<float> make_spirals(int _per_class, uint64_t _seed)
{
    rng noise{_seed};

    dataset<float> d;
    d.sample_shape = {2};
    d.label_shape  = {};
    d.features = make_array<float>(size_t(3 * _per_class * 2));
    d.labels   = make_array<int64_t>(size_t(3 * _per_class));
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < _per_class; ++i) {
            float r = float(i) / float(_per_class);                                        // radius 0 -> 1
            float a = float(c) * 2.094395f + r * 4.f + float(noise.normal(0.0, 0.15)) * r; // 2 pi / 3 per class
            d.features.push(r * std::cos(a));
            d.features.push(r * std::sin(a));
            d.labels.push(c);
        }//-
    return d;
}//()


/// accuracy of the network on a whole dataset (evaluation mode, no graph)
static float accuracy(Sequential<float> &_net, const dataset<float> &_data)
{
    no_grad_guard ng;
    _net.eval();
    data_loader<float> all{_data, 1024, false};
    int64_t right = 0;
    for (auto b : all) {
        array_t<int64_t> pred = argmax(_net(var<float>{b.x}).value(), 1).to_host();
        array_t<int64_t> y = b.y.to_host();
        for (size_t i = 0; i < y.size(); ++i)
            right += pred[i] == y[i];
    }//-
    _net.train();
    return float(right) / float(_data.size());
}//()


int main()
{
    std::printf("device: %s\n", default_context()->name().c_str());

    dataset<float> all = make_spirals(1000, 7);
    auto [train, test] = all.split(0.8, 1);
    std::printf("samples: %lld train, %lld test\n", (long long)train.size(), (long long)test.size());

    manual_seed(42);
    Sequential<float> net;
    net.emplace<Linear<float>>(2, 64);
    net.emplace<ReLU<float>>();
    net.emplace<Linear<float>>(64, 64);
    net.emplace<ReLU<float>>();
    net.emplace<Linear<float>>(64, 3);
    std::printf("parameters: %lld\n", (long long)net.parameter_count());

    Adam<float> opt{net.parameters(), 0.01f};
    data_loader<float> loader{train, 64, true, 3};

    double start = now();
    for (int epoch = 1; epoch <= 40; ++epoch) {
        float total = 0.f;
        int batches = 0;
        for (auto b : loader) {
            opt.zero_grad();
            var<float> loss = cross_entropy(net(var<float>{b.x}), b.y);
            loss.backward();
            opt.step();
            total += loss.item();
            ++batches;
        }//--
        if (epoch % 5 == 0)
            std::printf("epoch %2d  loss %.4f  train accuracy %.3f  test accuracy %.3f\n",
                        epoch, double(total / float(batches)), double(accuracy(net, train)), double(accuracy(net, test)));
    }//-
    double secs = now() - start;
    std::printf("training time: %.2f s\n", secs);

    // the trained weights in a file, loaded in a new network
    const char *tmp = std::getenv("TMPDIR");
    string_t path = format("%s/eml_mlp_spirals.eml", tmp ? tmp : "/tmp");
    if (!save(net, path.c_str()))
        return 1;
    Sequential<float> copy;
    copy.emplace<Linear<float>>(2, 64);
    copy.emplace<ReLU<float>>();
    copy.emplace<Linear<float>>(64, 64);
    copy.emplace<ReLU<float>>();
    copy.emplace<Linear<float>>(64, 3);
    if (!load(copy, path.c_str()))
        return 1;
    std::printf("saved to %s, the loaded copy has test accuracy %.3f\n", path.c_str(), double(accuracy(copy, test)));
    std::remove(path.c_str());

    return accuracy(net, test) > 0.9f ? 0 : 1;
}//()
