//
// Created by Fabio Gagliardi on 12/4/2026.
//
// dl/autograd.h: every gradient is compared with the numerical one (central differences)
//

#include "dl_test_utils.h"

#include <functional>

using namespace eml::dl;


class dl_autograd : public eml_dl_test::on_device
{
protected:
    using fn_t = std::function<varf(const std::vector<varf>&)>;

    struct input { std::vector<float> values; shape_t shape; };

    /// sum(out * w) with fixed weights: every output element has a different weight
    varf scalar_of(const varf &_out)
    {
        tensorf w = tensorf::uniform(_out.shape(), 0.5f, 1.5f, 1234, ctx);
        return sum(_out * varf{w});
    }//()

    /// compares the gradients of backward() with (f(x + e) - f(x - e)) / 2e for every element of every input
    void gradcheck(const std::vector<input> &_inputs, const fn_t &_f, float _eps = 1e-2f, float _tol = 3e-3f)
    {
        std::vector<varf> vars;
        for (const input &in : _inputs)
            vars.emplace_back(from(in.values, in.shape), true);
        varf loss = scalar_of(_f(vars));
        loss.backward();

        for (size_t k = 0; k < _inputs.size(); ++k) {
            ASSERT_TRUE(vars[k].grad().defined()) << "input " << k;
            auto analytic = vars[k].grad().to_host();
            ASSERT_EQ(analytic.size(), _inputs[k].values.size());

            for (size_t i = 0; i < analytic.size(); ++i) {
                auto eval = [&](float _delta){
                    no_grad_guard ng;
                    std::vector<varf> vs;
                    for (size_t j = 0; j < _inputs.size(); ++j) {
                        std::vector<float> v = _inputs[j].values;
                        if (j == k)
                            v[i] += _delta;
                        vs.emplace_back(from(v, _inputs[j].shape));
                    }//---
                    return double(scalar_of(_f(vs)).item());
                };
                double numeric = (eval(_eps) - eval(-_eps)) / (2.0 * double(_eps));
                EXPECT_NEAR(analytic[i], numeric, _tol + 2e-2 * std::abs(numeric))
                    << "input " << k << " element " << i;
            }//--
        }//-
    }//()

    static std::vector<float> values(size_t _n, float _lo, float _hi, unsigned _seed = 7)
    {
        std::vector<float> v(_n);
        uint64_t s = _seed;
        for (float &x : v) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            x = _lo + (_hi - _lo) * float(s >> 40) / float(1 << 24);
        }//-
        return v;
    }//()
};//[]
EML_DL_DEVICE_TESTS(dl_autograd);


TEST_P(dl_autograd, leaf_and_simple_chain)
{
    varf x{from({1, 2, 3}, {3}), true};
    varf y = sum(x * x * 2.f);              // dy/dx = 4x
    EXPECT_FALSE(y.is_leaf());
    EXPECT_TRUE(y.requires_grad());
    EXPECT_NEAR(y.item(), 28.f, 1e-5f);
    y.backward();
    EXPECT_VALUES_NEAR(x.grad(), (std::vector<float>{4, 8, 12}), 1e-5f);

    // the gradients of the leaves are added
    sum(x).backward();
    EXPECT_VALUES_NEAR(x.grad(), (std::vector<float>{5, 9, 13}), 1e-5f);
    x.zero_grad();
    EXPECT_FALSE(x.grad().defined());
}//()


TEST_P(dl_autograd, no_grad_and_detach)
{
    varf x{from({1, 2}, {2}), true};
    {
        no_grad_guard ng;
        EXPECT_FALSE(is_grad_enabled());
        varf y = x * 3.f;
        EXPECT_FALSE(y.requires_grad());
    }
    EXPECT_TRUE(is_grad_enabled());

    varf d = (x * 3.f).detach();
    EXPECT_FALSE(d.requires_grad());
    EXPECT_EML_DEATH(d.backward());

    varf c{from({1, 2}, {2})};            // constant: no graph
    EXPECT_FALSE((c * c).requires_grad());
}//()


TEST_P(dl_autograd, shared_input_and_diamond)
{
    // y = a * b with a = b = x: dy/dx = 2x, the two paths are summed
    varf x{from({3}, {1}), true};
    varf a = x * 2.f, b = x + 1.f;
    (a * b).backward(tensorf::ones({1}, ctx));        // d/dx (2x (x+1)) = 4x + 2
    EXPECT_VALUES_NEAR(x.grad(), (std::vector<float>{14}), 1e-5f);
}//()


TEST_P(dl_autograd, arithmetic_with_broadcasting)
{
    std::vector<input> in{{values(6, 0.5f, 2.f), {2, 3}}, {values(3, 0.5f, 2.f, 9), {3}}};
    gradcheck(in, [](auto &v){ return v[0] + v[1]; });
    gradcheck(in, [](auto &v){ return v[0] - v[1]; });
    gradcheck(in, [](auto &v){ return v[0] * v[1]; });
    gradcheck(in, [](auto &v){ return v[0] / v[1]; });
    gradcheck({{values(2, 0.5f, 2.f), {2, 1}}, {values(3, 0.5f, 2.f, 3), {1, 3}}},
              [](auto &v){ return v[0] * v[1]; });
}//()


TEST_P(dl_autograd, scalars)
{
    std::vector<input> in{{values(4, 0.5f, 2.f), {4}}};
    gradcheck(in, [](auto &v){ return -v[0] + 1.f; });
    gradcheck(in, [](auto &v){ return 3.f - v[0] * 2.f; });
    gradcheck(in, [](auto &v){ return v[0] / 4.f; });
    gradcheck(in, [](auto &v){ return 2.f / v[0]; });
}//()


TEST_P(dl_autograd, functions)
{
    std::vector<input> pos{{values(5, 0.5f, 2.f), {5}}};
    std::vector<input> any{{{-1.5f, -0.7f, 0.4f, 0.9f, 1.8f}, {5}}};
    gradcheck(any, [](auto &v){ return exp(v[0]); });
    gradcheck(pos, [](auto &v){ return log(v[0]); });
    gradcheck(pos, [](auto &v){ return sqrt(v[0]); });
    gradcheck(pos, [](auto &v){ return pow(v[0], 3.f); });
    gradcheck(any, [](auto &v){ return square(v[0]); });
    gradcheck(any, [](auto &v){ return abs(v[0]); });
    gradcheck(any, [](auto &v){ return tanh(v[0]); });
    gradcheck(any, [](auto &v){ return sigmoid(v[0]); });
    gradcheck(any, [](auto &v){ return relu(v[0]); });
    gradcheck(any, [](auto &v){ return leaky_relu(v[0], 0.1f); });
}//()


TEST_P(dl_autograd, reductions)
{
    std::vector<input> in{{values(24, -1.f, 1.f), {2, 3, 4}}};
    gradcheck(in, [](auto &v){ return sum(v[0]); });
    gradcheck(in, [](auto &v){ return mean(v[0]); });
    gradcheck(in, [](auto &v){ return sum(v[0], 1); });
    gradcheck(in, [](auto &v){ return mean(v[0], -1, true); });
    gradcheck(in, [](auto &v){ return mean(v[0], {0, 2}, false); });
    gradcheck(in, [](auto &v){ return max(v[0], 2); });
}//()


TEST_P(dl_autograd, max_with_ties)
{
    // repeated max: the whole gradient goes to the first one (the index of argmax), the sum stays g
    varf x{from({3, 1, 3,
                 2, 2, 2,
                 0, 5, 5}, {3, 3}), true};
    varf m = max(x, 1);
    EXPECT_VALUES_NEAR(m.value(), (std::vector<float>{3, 2, 5}), 0.f);
    m.backward(from({1, 2, 3}, {3}));
    EXPECT_VALUES_NEAR(x.grad(), (std::vector<float>{1, 0, 0,
                                                     2, 0, 0,
                                                     0, 3, 0}), 0.f);

    // along the first dimension, with keepdim
    varf y{from({4, 7,
                 4, 1}, {2, 2}), true};
    varf my = max(y, 0, true);
    EXPECT_EQ(my.shape(), (shape_t{1, 2}));
    my.backward(tensorf::ones({1, 2}, ctx));
    EXPECT_VALUES_NEAR(y.grad(), (std::vector<float>{1, 1,
                                                     0, 0}), 0.f);
}//()


TEST_P(dl_autograd, softmax)
{
    std::vector<input> in{{values(12, -2.f, 2.f), {3, 4}}};
    gradcheck(in, [](auto &v){ return softmax(v[0], 1); });
    gradcheck(in, [](auto &v){ return softmax(v[0], 0); });
    gradcheck(in, [](auto &v){ return log_softmax(v[0], -1); });
}//()


TEST_P(dl_autograd, matmul)
{
    gradcheck({{values(6, -1.f, 1.f), {2, 3}}, {values(12, -1.f, 1.f, 3), {3, 4}}},
              [](auto &v){ return matmul(v[0], v[1]); });
    gradcheck({{values(12, -1.f, 1.f), {2, 2, 3}}, {values(24, -1.f, 1.f, 3), {2, 3, 4}}},
              [](auto &v){ return matmul(v[0], v[1]); });
    gradcheck({{values(12, -1.f, 1.f), {2, 2, 3}}, {values(12, -1.f, 1.f, 3), {3, 4}}},
              [](auto &v){ return matmul(v[0], v[1]); });
    // not contiguous: the transpose of a parameter (as in Linear)
    gradcheck({{values(6, -1.f, 1.f), {2, 3}}, {values(12, -1.f, 1.f, 3), {4, 3}}},
              [](auto &v){ return matmul(v[0], transpose(v[1], 0, 1)); });
    gradcheck({{values(6, -1.f, 1.f), {3, 2}}, {values(12, -1.f, 1.f, 3), {4, 3}}},
              [](auto &v){ return matmul(transpose(v[0], 0, 1), transpose(v[1], 0, 1)); });
    gradcheck({{values(12, -1.f, 1.f), {2, 3, 2}}, {values(24, -1.f, 1.f, 3), {2, 4, 3}}},
              [](auto &v){ return matmul(transpose(v[0], 1, 2), transpose(v[1], 1, 2)); });
    gradcheck({{values(12, -1.f, 1.f), {2, 3, 2}}, {values(12, -1.f, 1.f, 3), {4, 3}}},
              [](auto &v){ return matmul(transpose(v[0], 1, 2), transpose(v[1], 0, 1)); });
}//()


TEST_P(dl_autograd, matmul_transposed_gradient_is_contiguous)
{
    // Linear: x @ W^T. the gradient of W arrives contiguous, without a copy
    varf x{tensorf::uniform({5, 3}, -1.f, 1.f, 1, ctx), true};
    varf w{tensorf::uniform({4, 3}, -1.f, 1.f, 2, ctx), true};
    sum(matmul(x, transpose(w, 0, 1))).backward();
    EXPECT_TRUE(w.grad().is_contiguous());
    EXPECT_TRUE(x.grad().is_contiguous());
}//()


TEST_P(dl_autograd, views)
{
    std::vector<input> in{{values(24, -1.f, 1.f), {2, 3, 4}}};
    gradcheck(in, [](auto &v){ return reshape(v[0], {6, 4}) * reshape(v[0], {6, 4}); });
    gradcheck(in, [](auto &v){ return flatten(v[0], 1) * 2.f; });
    gradcheck(in, [](auto &v){ return transpose(v[0], 0, 2) * transpose(v[0], 0, 2); });
    gradcheck(in, [](auto &v){ return permute(v[0], {2, 0, 1}) * 3.f; });
    gradcheck(in, [](auto &v){ return narrow(v[0], 2, 1, 2) * 3.f; });
    gradcheck(in, [](auto &v){ return select(v[0], 1, 2) * 3.f; });
    gradcheck(in, [](auto &v){ return squeeze(unsqueeze(v[0], 1), 1) * 2.f; });
    gradcheck({{values(3, -1.f, 1.f), {3, 1}}}, [](auto &v){ return expand(v[0], {2, 3, 4}) * 1.f; });
}//()


TEST_P(dl_autograd, cat)
{
    gradcheck({{values(6, -1.f, 1.f), {2, 3}}, {values(4, -1.f, 1.f, 3), {2, 2}}},
              [](auto &v){ return cat({v[0], v[1], v[0]}, 1); });
    gradcheck({{values(6, -1.f, 1.f), {2, 3}}, {values(3, -1.f, 1.f, 3), {1, 3}}},
              [](auto &v){ return cat({v[0], v[1]}, 0); });
}//()


TEST_P(dl_autograd, conv2d)
{
    // stride 1 and 2, padding, bias; the value is checked with a direct computation
    std::vector<input> in{{values(2 * 2 * 5 * 5, -1.f, 1.f), {2, 2, 5, 5}},
                          {values(3 * 2 * 3 * 3, -1.f, 1.f, 3), {3, 2, 3, 3}},
                          {values(3, -1.f, 1.f, 5), {3}}};
    gradcheck(in, [](auto &v){ return conv2d(v[0], v[1], v[2], 1, 0); });
    gradcheck(in, [](auto &v){ return conv2d(v[0], v[1], v[2], 2, 1); });
    gradcheck(in, [](auto &v){ return conv2d(v[0], v[1], v[2], 1, 1, 2); });
}//()


TEST_P(dl_autograd, conv2d_value)
{
    // 1 image 1 channel 3x3, kernel 2x2 of ones: every output is the sum of a 2x2 window
    varf x{from({1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 1, 3, 3})};
    varf w{tensorf::ones({1, 1, 2, 2}, ctx)};
    varf y = conv2d(x, w, varf{});
    EXPECT_EQ(y.shape(), (shape_t{1, 1, 2, 2}));
    EXPECT_VALUES_NEAR(y.value(), (std::vector<float>{12, 16, 24, 28}), 1e-5f);

    // padding 1: the corners see only one value... and three zeros
    varf yp = conv2d(x, w, varf{tensorf::scalar(0.f, ctx).reshape({1})}, 1, 1);
    EXPECT_EQ(yp.shape(), (shape_t{1, 1, 4, 4}));
    EXPECT_NEAR(yp.value().to_host()[0], 1.f, 1e-6f);
    EXPECT_NEAR(yp.value().to_host()[15], 9.f, 1e-6f);
}//()


TEST_P(dl_autograd, max_pool2d)
{
    // distinct values: the max of every window is unique, the gradient is well defined
    std::vector<float> v(2 * 2 * 4 * 6);
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = float((i * 37) % v.size()) * 0.1f;
    gradcheck({{v, {2, 2, 4, 6}}}, [](auto &x){ return max_pool2d(x[0], 2); }, 1e-2f);
    gradcheck({{v, {2, 2, 4, 6}}}, [](auto &x){ return max_pool2d(x[0], 3, 1, 1); }, 1e-2f);

    varf x{from({1, 5, 2, 0,
                 3, 4, 8, 1,
                 0, 0, 1, 1,
                 9, 0, 1, 2}, {1, 1, 4, 4})};
    EXPECT_VALUES_NEAR(max_pool2d(x, 2).value(), (std::vector<float>{5, 8, 9, 2}), 0.f);
}//()


TEST_P(dl_autograd, global_avg_pool)
{
    gradcheck({{values(2 * 3 * 2 * 2, -1.f, 1.f), {2, 3, 2, 2}}}, [](auto &v){ return global_avg_pool2d(v[0]); });
}//()


TEST_P(dl_autograd, dropout)
{
    varf x{tensorf::ones({1000}, ctx), true};
    varf y = dropout(x, 0.25f, 42);
    auto h = y.value().to_host();
    int zeros = 0;
    for (float v : h) {
        EXPECT_TRUE(v == 0.f || std::abs(v - 1.f / 0.75f) < 1e-5f);
        zeros += v == 0.f;
    }//-
    EXPECT_GT(zeros, 180);
    EXPECT_LT(zeros, 320);

    // the gradient uses the same mask
    sum(y).backward();
    auto g = x.grad().to_host();
    for (size_t i = 0; i < h.size(); ++i)
        EXPECT_FLOAT_EQ(g[i], h[i]);

    // evaluation: identity
    varf e = dropout(x, 0.25f, 42, false);
    EXPECT_TRUE(e.value().shares_storage(x.value()));
}//()


TEST_P(dl_autograd, deep_chain)
{
    // 5000 nodes: the backward is not recursive
    varf x{from({1.f}, {1}), true};
    varf y = x;
    for (int i = 0; i < 5000; ++i)
        y = y * 1.0001f;
    y.backward(tensorf::ones({1}, ctx));
    EXPECT_NEAR(x.grad().item(), std::pow(1.0001f, 5000.f), 1e-2f);
}//()


TEST_P(dl_autograd, graph_released_after_backward)
{
    varf x{from({2}, {1}), true};
    varf y = x * x;
    y.backward(tensorf::ones({1}, ctx));
    // the node of y is not part of a graph anymore
    EXPECT_FALSE(y.requires_grad());
    EXPECT_EML_DEATH(y.backward(tensorf::ones({1}, ctx)));
}//()
