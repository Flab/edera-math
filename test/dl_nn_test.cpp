//
// Created by Fabio Gagliardi on 12/4/2026.
//
// dl/nn.h, dl/loss.h, dl/optim.h: layers, losses, optimizers and small trainings on the device
//

#include "dl_test_utils.h"

#include <cmath>

using namespace eml::dl;


class dl_nn : public eml_dl_test::on_device {};
EML_DL_DEVICE_TESTS(dl_nn);



//----LAYERS

TEST_P(dl_nn, linear)
{
    Linear<float> l{3, 2, true, ctx, 11};
    EXPECT_EQ(l.weight.shape(), (shape_t{2, 3}));
    EXPECT_EQ(l.bias.shape(), (shape_t{2}));
    EXPECT_EQ(l.parameter_count(), 8);

    // the init is in [-1/sqrt(3), 1/sqrt(3)]
    for (float w : l.weight.value().to_host())
        EXPECT_LE(std::abs(w), 1.f / std::sqrt(3.f));

    l.weight.value().copy_(from({1, 0, 0, 0, 1, 1}, {2, 3}));
    l.bias.value().copy_(from({10, 20}, {2}));
    varf y = l(varf{from({1, 2, 3, 4, 5, 6}, {2, 3})});
    EXPECT_VALUES_NEAR(y.value(), (std::vector<float>{11, 25, 14, 31}), 1e-5f);

    // same seed, same weights
    Linear<float> a{4, 4, true, ctx, 5}, b{4, 4, true, ctx, 5};
    EXPECT_TRUE(allclose(a.weight.value(), b.weight.value(), 0.f, 0.f));
}//()


TEST_P(dl_nn, sequential_names_and_modes)
{
    Sequential<float> net;
    net.emplace<Linear<float>>(4, 8, true, ctx, 1);
    net.emplace<BatchNorm<float>>(8, 0.1f, 1e-5f, ctx);
    net.emplace<ReLU<float>>();
    net.emplace<Dropout<float>>(0.5f, 3);
    net.emplace<Linear<float>>(8, 2, false, ctx, 2);

    std::vector<std::string> names;
    for (auto &[n, p] : net.named_parameters())
        names.push_back(n.c_str());
    EXPECT_EQ(names, (std::vector<std::string>{"0.weight", "0.bias", "1.weight", "1.bias", "4.weight"}));
    EXPECT_EQ(net.named_buffers().size(), 2u);
    EXPECT_STREQ(net.named_buffers()[0].name.c_str(), "1.running_mean");

    EXPECT_TRUE(net[3]->is_training());
    net.eval();
    EXPECT_FALSE(net[3]->is_training());
    EXPECT_FALSE(net[1]->is_training());

    varf y = net(varf{tensorf::normal({5, 4}, 0.f, 1.f, 9, ctx)});
    EXPECT_EQ(y.shape(), (shape_t{5, 2}));
}//()


TEST_P(dl_nn, conv_net_shapes)
{
    Sequential<float> net{
        make_ref<Conv2d<float>>(1, 4, 3, 1, 1, true, ctx, 1),
        make_ref<ReLU<float>>(),
        make_ref<MaxPool2d<float>>(2),
        make_ref<Conv2d<float>>(4, 8, 3, 2, 0, true, ctx, 2),
        make_ref<GlobalAvgPool2d<float>>(),
        make_ref<Linear<float>>(8, 3, true, ctx, 3),
    };
    varf x{tensorf::normal({2, 1, 12, 12}, 0.f, 1.f, 4, ctx)};
    varf y = net(x);
    EXPECT_EQ(y.shape(), (shape_t{2, 3}));

    cross_entropy(y, tensor<int64_t>::from_host({0, 2}, {2}, ctx)).backward();
    for (auto &[n, p] : net.named_parameters())
        EXPECT_TRUE(p.grad().defined()) << n.c_str();
}//()


TEST_P(dl_nn, batch_norm)
{
    BatchNorm<float> bn{2, 0.5f, 0.f, ctx};
    // feature 0: 1, 3 (mean 2, var 1); feature 1: 0, 4 (mean 2, var 4)
    varf x{from({1, 0, 3, 4}, {2, 2})};
    varf y = bn(x);
    EXPECT_VALUES_NEAR(y.value(), (std::vector<float>{-1, -1, 1, 1}), 1e-5f);
    // running: 0.5 * 0 + 0.5 * mean;  0.5 * 1 + 0.5 * var * 2 / 1 (unbiased)
    EXPECT_VALUES_NEAR(bn.running_mean, (std::vector<float>{1, 1}), 1e-5f);
    EXPECT_VALUES_NEAR(bn.running_var,  (std::vector<float>{1.5f, 4.5f}), 1e-5f);

    bn.eval();
    varf e = bn(varf{from({1, 1}, {1, 2})});
    EXPECT_VALUES_NEAR(e.value(), (std::vector<float>{0, 0}), 1e-5f);

    // 4D: the statistics are per channel
    BatchNorm<float> bn2{3, 0.1f, 1e-5f, ctx};
    varf x4{tensorf::normal({4, 3, 5, 5}, 2.f, 3.f, 7, ctx), true};
    varf y4 = bn2(x4);
    tensorf m = mean(mean(mean(y4.value(), 3), 2), 0);
    EXPECT_VALUES_NEAR(m, (std::vector<float>{0, 0, 0}), 1e-4f);
    sum(y4 * y4 * y4).backward();
    EXPECT_TRUE(x4.grad().defined());
    EXPECT_TRUE(bn2.weight.grad().defined());
}//()


TEST_P(dl_nn, init)
{
    tensorf k = init::kaiming_normal<float>({256, 64}, 64, 3, ctx);
    auto h = k.to_host();
    double s2 = 0;
    for (float v : h)
        s2 += double(v) * v;
    EXPECT_NEAR(std::sqrt(s2 / double(h.size())), std::sqrt(2.0 / 64.0), 0.01);

    tensorf x = init::xavier_uniform<float>({100, 100}, 100, 100, 4, ctx);
    EXPECT_LE(max(abs(x)).item(), float(std::sqrt(6.0 / 200.0)));
}//()



//----LOSSES

TEST_P(dl_nn, losses)
{
    varf p{from({1, 2, 3}, {3}), true};
    varf l = mse_loss(p, from({1, 0, 0}, {3}));
    EXPECT_NEAR(l.item(), (0 + 4 + 9) / 3.f, 1e-5f);
    l.backward();
    EXPECT_VALUES_NEAR(p.grad(), (std::vector<float>{0, 4.f / 3, 2}), 1e-5f);

    EXPECT_NEAR(l1_loss(p, from({0, 0, 0}, {3})).item(), 2.f, 1e-5f);

    // cross-entropy: -log softmax of the right class
    varf z{from({1, 2, 3, 1, 1, 1}, {2, 3}), true};
    tensor<int64_t> t = tensor<int64_t>::from_host({2, 0}, {2}, ctx);
    float e = -0.5f * (std::log(std::exp(3.f) / (std::exp(1.f) + std::exp(2.f) + std::exp(3.f))) + std::log(1.f / 3));
    varf ce = cross_entropy(z, t);
    EXPECT_NEAR(ce.item(), e, 1e-5f);
    ce.backward();
    // the gradient is (softmax - one_hot) / N
    auto g = z.grad().to_host();
    float s = std::exp(1.f) + std::exp(2.f) + std::exp(3.f);
    EXPECT_NEAR(g[2], (std::exp(3.f) / s - 1) / 2, 1e-5f);
    EXPECT_NEAR(g[3], (1.f / 3 - 1) / 2, 1e-5f);
    EXPECT_NEAR(g[4], (1.f / 3) / 2, 1e-5f);

    // stable for large logits
    varf big{from({1000, 0, -1000, 0}, {2, 2})};
    EXPECT_NEAR(cross_entropy(big, tensor<int64_t>::from_host({0, 1}, {2}, ctx)).item(), 0.f, 1e-5f);

    varf bl{from({0, 100, -100}, {3}), true};
    varf bce = binary_cross_entropy_with_logits(bl, from({1, 1, 0}, {3}));
    EXPECT_NEAR(bce.item(), std::log(2.f) / 3, 1e-5f);
    bce.backward();
    EXPECT_VALUES_NEAR(bl.grad(), (std::vector<float>{-0.5f / 3, 0, 0}), 1e-5f);    // (sigmoid - y) / N
}//()



//----OPTIMIZERS

TEST_P(dl_nn, sgd_step)
{
    varf w{from({1, 2}, {2}), true};
    SGD<float> opt{{w}, 0.1f};
    sum(w * w).backward();                 // g = 2w
    opt.step();
    EXPECT_VALUES_NEAR(w.value(), (std::vector<float>{0.8f, 1.6f}), 1e-6f);

    // momentum: v1 = g1, v2 = 0.9 v1 + g2
    varf m{from({1}, {1}), true};
    SGD<float> om{{m}, 0.1f, 0.9f};
    for (int i = 0; i < 2; ++i) {
        om.zero_grad();
        sum(m * 1.f).backward();           // g = 1
        om.step();
    }//-
    EXPECT_VALUES_NEAR(m.value(), (std::vector<float>{1 - 0.1f - 0.19f}), 1e-6f);

    EXPECT_EML_DEATH(SGD<float>({varf{from({1}, {1})}}, 0.1f));
}//()


TEST_P(dl_nn, adam_step)
{
    // the first step of Adam moves every parameter by lr (with sign of the gradient)
    varf w{from({1, -2, 3}, {3}), true};
    Adam<float> opt{{w}, 0.01f};
    sum(w * w).backward();
    opt.step();
    EXPECT_VALUES_NEAR(w.value(), (std::vector<float>{0.99f, -1.99f, 2.99f}), 1e-5f);
    EXPECT_EQ(opt.steps(), 1);

    // AdamW: the decay does not pass through the moments
    varf d{from({1}, {1}), true};
    Adam<float> aw{{d}, 0.1f, 0.9f, 0.999f, 1e-8f, 0.5f, true};
    sum(d * 0.f).backward();
    aw.step();
    EXPECT_VALUES_NEAR(d.value(), (std::vector<float>{1 - 0.1f * 0.5f}), 1e-6f);
}//()


TEST_P(dl_nn, optimizer_buffer)
{
    // the parameters become views of one buffer: the modules see the same values, the steps change them
    Linear<float> a{3, 4, true, ctx, 1}, b{4, 2, false, ctx, 2};
    array_t<varf> ps = a.parameters();
    for (const varf &p : b.parameters())
        ps.push_expand(p);
    ps.push_expand(ps[0]);                                   // the same parameter twice: counted once
    std::vector<float> w0 = eml_dl_test::host(a.weight.value());

    SGD<float> opt{ps, 0.5f};
    EXPECT_EQ(opt.params().size(), 3u);
    const tensorf &buf = opt.parameter_buffer();
    EXPECT_EQ(buf.numel(), 3 * 64);                          // every parameter aligned to 64 elements
    for (const varf &p : opt.params())
        EXPECT_TRUE(p.value().shares_storage(buf));
    EXPECT_VALUES_NEAR(a.weight.value(), w0, 0.f);
    EXPECT_VALUES_NEAR(buf.narrow(0, 0, 12), w0, 0.f);

    // a step with gradients only for a: b (no gradient) does not move
    std::vector<float> wb = eml_dl_test::host(b.weight.value());
    sum(a(varf{tensorf::ones({1, 3}, ctx)})).backward();     // d/dW = 1, d/db = 1
    opt.step();
    std::vector<float> w1;
    for (float x : w0)
        w1.push_back(x - 0.5f);
    EXPECT_VALUES_NEAR(a.weight.value(), w1, 1e-6f);
    EXPECT_VALUES_NEAR(b.weight.value(), wb, 0.f);

    // a value replaced from outside goes back into the buffer at the next step
    a.bias.value() = tensorf::zeros({4}, ctx);
    opt.zero_grad();
    sum(a.bias * 1.f).backward();
    opt.step();
    EXPECT_TRUE(a.bias.value().shares_storage(buf));
    EXPECT_VALUES_NEAR(a.bias.value(), (std::vector<float>{-0.5f, -0.5f, -0.5f, -0.5f}), 1e-6f);
    a.bias.value() = tensorf::zeros({5}, ctx);
    EXPECT_EML_DEATH(opt.step());

    // more parameters than one fused launch takes (32): every one updated
    std::vector<varf> many;
    array_t<varf> list = make_array<varf>(40);
    for (int i = 0; i < 40; ++i) {
        many.emplace_back(tensorf::full({int64_t(i % 5 + 1)}, float(i), ctx), true);
        list.push_expand(many.back());
    }//-
    Adam<float> adam{list, 0.01f};
    varf total = sum(many[0]);
    for (int i = 1; i < 40; ++i)
        total = total + sum(many[i] * float(i % 2 ? 1 : -1));
    total.backward();
    adam.step();
    for (int i = 0; i < 40; ++i) {
        SCOPED_TRACE(i);
        float want = float(i) + (i % 2 || i == 0 ? -0.01f : 0.01f);
        EXPECT_VALUES_NEAR(many[i].value(), std::vector<float>(size_t(i % 5 + 1), want), 1e-5f);
    }//-

    // no parameters: nothing to do
    SGD<float> none{array_t<varf>{}, 0.1f};
    none.step();
}//()


TEST_P(dl_nn, clip_grad_norm)
{
    varf a{from({0, 0}, {2}), true}, b{from({0}, {1}), true};
    sum(a * varf{from({3, 0}, {2})}).backward();
    sum(b * 4.f).backward();
    float n = clip_grad_norm<float>({a, b}, 1.f);
    EXPECT_NEAR(n, 5.f, 1e-5f);
    EXPECT_VALUES_NEAR(a.grad(), (std::vector<float>{0.6f, 0}), 1e-6f);
    EXPECT_VALUES_NEAR(b.grad(), (std::vector<float>{0.8f}), 1e-6f);
}//()



//----TRAINING

TEST_P(dl_nn, linear_regression_sgd)
{
    // y = 2 x0 - 3 x1 + 1
    tensorf x = tensorf::uniform({256, 2}, -1.f, 1.f, 5, ctx);
    tensorf y = (x.narrow(1, 0, 1) * 2.f - x.narrow(1, 1, 1) * 3.f) + 1.f;

    Linear<float> l{2, 1, true, ctx, 8};
    SGD<float> opt{l.parameters(), 0.1f, 0.9f};
    float loss = 0;
    for (int i = 0; i < 300; ++i) {
        opt.zero_grad();
        varf lv = mse_loss(l(varf{x}), y);
        lv.backward();
        opt.step();
        loss = lv.item();
    }//-
    EXPECT_LT(loss, 1e-6f);
    EXPECT_VALUES_NEAR(l.weight.value(), (std::vector<float>{2, -3}), 1e-3f);
    EXPECT_VALUES_NEAR(l.bias.value(), (std::vector<float>{1}), 1e-3f);
}//()


TEST_P(dl_nn, mlp_learns_xor)
{
    tensorf x = from({0, 0, 0, 1, 1, 0, 1, 1}, {4, 2});
    tensor<int64_t> t = tensor<int64_t>::from_host({0, 1, 1, 0}, {4}, ctx);

    Sequential<float> net{
        make_ref<Linear<float>>(2, 16, true, ctx, 21),
        make_ref<Tanh<float>>(),
        make_ref<Linear<float>>(16, 2, true, ctx, 22),
    };
    Adam<float> opt{net.parameters(), 0.05f};
    for (int i = 0; i < 200; ++i) {
        opt.zero_grad();
        cross_entropy(net(varf{x}), t).backward();
        opt.step();
    }//-
    no_grad_guard ng;
    auto pred = argmax(net(varf{x}).value(), 1).to_host();
    EXPECT_EQ(pred, (std::vector<int64_t>{0, 1, 1, 0}));
}//()


TEST_P(dl_nn, cnn_learns_bars)
{
    // 8x8 images with a vertical or a horizontal bar: the class is the direction
    const int n = 64;
    std::vector<float> img(size_t(n) * 64, 0.f);
    std::vector<int64_t> lab(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        int pos = 1 + (i * 5) % 6;
        lab[size_t(i)] = i % 2;
        for (int k = 0; k < 8; ++k)
            img[size_t(i) * 64 + size_t(i % 2 ? k * 8 + pos : pos * 8 + k)] = 1.f;
    }//-
    tensorf x = from(img, {n, 1, 8, 8});
    tensor<int64_t> t = from_t(lab, {n});

    Sequential<float> net{
        make_ref<Conv2d<float>>(1, 4, 3, 1, 1, true, ctx, 31),
        make_ref<BatchNorm<float>>(4, 0.1f, 1e-5f, ctx),
        make_ref<ReLU<float>>(),
        make_ref<MaxPool2d<float>>(2),
        make_ref<Flatten<float>>(),
        make_ref<Dropout<float>>(0.1f, 32),
        make_ref<Linear<float>>(4 * 4 * 4, 2, true, ctx, 33),
    };
    Adam<float> opt{net.parameters(), 0.02f};
    for (int i = 0; i < 60; ++i) {
        opt.zero_grad();
        cross_entropy(net(varf{x}), t).backward();
        opt.step();
    }//-

    net.eval();
    no_grad_guard ng;
    auto pred = argmax(net(varf{x}).value(), 1).to_host();
    int right = 0;
    for (int i = 0; i < n; ++i)
        right += pred[size_t(i)] == lab[size_t(i)];
    EXPECT_GE(right, n - 2);
}//()
