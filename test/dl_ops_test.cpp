//
// Created by Fabio Gagliardi on 12/2/2026.
//
// tensor_ops.h
//

#include "dl_test_utils.h"

#include <cmath>

using namespace eml::dl;


class dl_ops : public eml_dl_test::on_device {};
EML_DL_DEVICE_TESTS(dl_ops);


TEST_P(dl_ops, arithmetic)
{
    tensorf a = from({1, 2, 3, 4}, {2, 2});
    tensorf b = from({4, 3, 2, 1}, {2, 2});

    EXPECT_VALUES_NEAR(a + b, (std::vector<float>{5, 5, 5, 5}), 0.f);
    EXPECT_VALUES_NEAR(a - b, (std::vector<float>{-3, -1, 1, 3}), 0.f);
    EXPECT_VALUES_NEAR(a * b, (std::vector<float>{4, 6, 6, 4}), 0.f);
    EXPECT_VALUES_NEAR(a / b, (std::vector<float>{0.25f, 2.f / 3.f, 1.5f, 4}), 1e-6f);

    EXPECT_VALUES_NEAR(a + 1.f, (std::vector<float>{2, 3, 4, 5}), 0.f);
    EXPECT_VALUES_NEAR(10.f - a, (std::vector<float>{9, 8, 7, 6}), 0.f);
    EXPECT_VALUES_NEAR(a * 2.f, (std::vector<float>{2, 4, 6, 8}), 0.f);
    EXPECT_VALUES_NEAR(1.f / a, (std::vector<float>{1, 0.5f, 1.f / 3.f, 0.25f}), 1e-6f);
    EXPECT_VALUES_NEAR(-a, (std::vector<float>{-1, -2, -3, -4}), 0.f);

    EXPECT_VALUES_NEAR(maximum(a, b), (std::vector<float>{4, 3, 3, 4}), 0.f);
    EXPECT_VALUES_NEAR(minimum(a, b), (std::vector<float>{1, 2, 2, 1}), 0.f);
}//()


TEST_P(dl_ops, broadcasting)
{
    tensorf m   = from({1, 2, 3, 4, 5, 6}, {2, 3});
    tensorf row = from({10, 20, 30}, {3});
    tensorf col = from({100, 200}, {2, 1});

    EXPECT_VALUES_NEAR(m + row, (std::vector<float>{11, 22, 33, 14, 25, 36}), 0.f);
    EXPECT_VALUES_NEAR(m + col, (std::vector<float>{101, 102, 103, 204, 205, 206}), 0.f);
    EXPECT_EQ((col * row).shape(), (shape_t{2, 3}));                          // outer product
    EXPECT_VALUES_NEAR(col * row, (std::vector<float>{1000, 2000, 3000, 2000, 4000, 6000}), 0.f);
    EXPECT_VALUES_NEAR(m * tensorf::scalar(2.f, ctx), (std::vector<float>{2, 4, 6, 8, 10, 12}), 0.f);

    EXPECT_EML_DEATH(m + from({1, 2}, {2}));
}//()


TEST_P(dl_ops, not_contiguous_inputs)
{
    tensorf m = from({1, 2, 3, 4, 5, 6}, {2, 3});
    tensorf t = m.t();                                           // (3, 2)
    EXPECT_VALUES_NEAR(t * 1.f, (std::vector<float>{1, 4, 2, 5, 3, 6}), 0.f);
    EXPECT_VALUES_NEAR(t + t, (std::vector<float>{2, 8, 4, 10, 6, 12}), 0.f);
    EXPECT_VALUES_NEAR(m.narrow(1, 1, 2) - 1.f, (std::vector<float>{1, 2, 4, 5}), 0.f);
}//()


TEST_P(dl_ops, in_place)
{
    tensorf a = from({1, 2, 3, 4, 5, 6}, {2, 3});
    tensorf keep = a;

    a += from({1, 1, 1}, {3});
    EXPECT_TRUE(a.shares_storage(keep));            // no new memory
    EXPECT_VALUES_NEAR(keep, (std::vector<float>{2, 3, 4, 5, 6, 7}), 0.f);

    a *= from({2, 0.5f}, {2, 1});
    EXPECT_VALUES_NEAR(a, (std::vector<float>{4, 6, 8, 2.5f, 3, 3.5f}), 0.f);

    // sgd step: w -= lr * g
    tensorf w = from({1, 1}, {2});
    axpy_(w, -0.1f, from({2, -4}, {2}));
    EXPECT_VALUES_NEAR(w, (std::vector<float>{0.8f, 1.4f}), 1e-6f);

    // in place on a view: only the view changes
    tensorf z = tensorf::zeros({2, 2}, ctx);
    tensorf col = z.narrow(1, 1, 1);
    col += tensorf::scalar(3.f, ctx);
    EXPECT_VALUES_NEAR(z, (std::vector<float>{0, 3, 0, 3}), 0.f);

    EXPECT_EML_DEATH(a += from({1, 2}, {2}));
}//()


TEST_P(dl_ops, unary)
{
    tensorf a = from({-2, -0.5f, 0, 1, 4}, {5});
    EXPECT_VALUES_NEAR(abs(a),  (std::vector<float>{2, 0.5f, 0, 1, 4}), 0.f);
    EXPECT_VALUES_NEAR(relu(a), (std::vector<float>{0, 0, 0, 1, 4}), 0.f);
    EXPECT_VALUES_NEAR(exp(a),  (std::vector<float>{std::exp(-2.f), std::exp(-0.5f), 1, std::exp(1.f), std::exp(4.f)}), 1e-4f);
    EXPECT_VALUES_NEAR(tanh(a), (std::vector<float>{std::tanh(-2.f), std::tanh(-0.5f), 0, std::tanh(1.f), std::tanh(4.f)}), 1e-6f);

    tensorf p = from({1, 4, 9}, {3});
    EXPECT_VALUES_NEAR(sqrt(p), (std::vector<float>{1, 2, 3}), 1e-6f);
    EXPECT_VALUES_NEAR(log(p),  (std::vector<float>{0, std::log(4.f), std::log(9.f)}), 1e-6f);
    EXPECT_VALUES_NEAR(pow(p, 0.5f), (std::vector<float>{1, 2, 3}), 1e-5f);

    // sigmoid: no overflow with big values
    EXPECT_VALUES_NEAR(sigmoid(from({-1000, -1, 0, 1, 1000}, {5})),
                       (std::vector<float>{0, 1.f / (1.f + std::exp(1.f)), 0.5f, 1.f / (1.f + std::exp(-1.f)), 1}), 1e-6f);

    // map with any function
    EXPECT_VALUES_NEAR(map(p, [](float x){ return x * x + 1.f; }), (std::vector<float>{2, 17, 82}), 0.f);
}//()


TEST_P(dl_ops, reduce_all)
{
    tensorf a = from({3, -1, 4, 1, -5, 9}, {2, 3});
    EXPECT_FLOAT_EQ(sum(a).item(), 11.f);
    EXPECT_FLOAT_EQ(mean(a).item(), 11.f / 6.f);
    EXPECT_FLOAT_EQ(max(a).item(), 9.f);
    EXPECT_FLOAT_EQ(min(a).item(), -5.f);
    EXPECT_EQ(sum(a).rank(), 0);

    // more elements than the partial sums: 2 passes
    tensorf big = tensorf::ones({1000003}, ctx);
    EXPECT_FLOAT_EQ(sum(big).item(), 1000003.f);
    tensorf r = tensorf::arange(100000, ctx);
    EXPECT_FLOAT_EQ(max(r).item(), 99999.f);
    EXPECT_FLOAT_EQ(min(r - 7.f).item(), -7.f);

    // on a view
    EXPECT_FLOAT_EQ(sum(a.t()).item(), 11.f);
    EXPECT_FLOAT_EQ(sum(tensorf::empty({0}, ctx)).item(), 0.f);
    EXPECT_EML_DEATH(max(tensorf::empty({0}, ctx)));
}//()


TEST_P(dl_ops, reduce_dim)
{
    tensorf a = from({1, 2, 3, 4, 5, 6}, {2, 3});

    EXPECT_VALUES_NEAR(sum(a, 0), (std::vector<float>{5, 7, 9}), 0.f);
    EXPECT_VALUES_NEAR(sum(a, 1), (std::vector<float>{6, 15}), 0.f);
    EXPECT_EQ(sum(a, 1).shape(), (shape_t{2}));
    EXPECT_EQ(sum(a, 1, true).shape(), (shape_t{2, 1}));
    EXPECT_VALUES_NEAR(mean(a, -1), (std::vector<float>{2, 5}), 1e-6f);
    EXPECT_VALUES_NEAR(max(a, 0), (std::vector<float>{4, 5, 6}), 0.f);

    // the middle dimension of a 3d tensor
    tensorf b = tensorf::arange(24, ctx).reshape({2, 3, 4});
    EXPECT_VALUES_NEAR(sum(b, 1), (std::vector<float>{12, 15, 18, 21, 48, 51, 54, 57}), 0.f);

    // keepdim: it can be used with broadcasting (center the rows)
    tensorf centered = a - mean(a, 1, true);
    EXPECT_VALUES_NEAR(centered, (std::vector<float>{-1, 0, 1, -1, 0, 1}), 1e-6f);

    tensorf scores = from({0.1f, 0.7f, 0.2f,  0.5f, 0.5f, 0.1f}, {2, 3});
    EXPECT_EQ(argmax(scores, 1).to_host(), (std::vector<int64_t>{1, 0}));     // the first one if equal
    EXPECT_EQ(argmax(scores, 0).to_host(), (std::vector<int64_t>{1, 0, 0}));
    EXPECT_EML_DEATH(sum(a, 2));
}//()


TEST_P(dl_ops, softmax)
{
    tensorf a = from({1, 2, 3, 1, 1, 1}, {2, 3});
    tensorf s = softmax(a);
    float e1 = std::exp(1.f), e2 = std::exp(2.f), e3 = std::exp(3.f), t = e1 + e2 + e3;
    EXPECT_VALUES_NEAR(s, (std::vector<float>{e1 / t, e2 / t, e3 / t, 1.f / 3, 1.f / 3, 1.f / 3}), 1e-6f);
    EXPECT_VALUES_NEAR(sum(s, 1), (std::vector<float>{1, 1}), 1e-6f);

    // stable with big values (exp(1000) is inf)
    tensorf big = softmax(from({1000, 1001, 1002}, {3}));
    EXPECT_VALUES_NEAR(big, (std::vector<float>{e1 / t, e2 / t, e3 / t}), 1e-6f);

    // along dimension 0
    EXPECT_VALUES_NEAR(sum(softmax(a, 0), 0), (std::vector<float>{1, 1, 1}), 1e-6f);

    // log_softmax == log(softmax), finite also where softmax is 0
    EXPECT_TRUE(allclose(log_softmax(a), log(s), 1e-5f, 1e-5f));
    auto ls = log_softmax(from({0, 200}, {2})).to_host();
    EXPECT_NEAR(ls[0], -200.f, 1e-3f);
    EXPECT_NEAR(ls[1], 0.f, 1e-6f);
}//()


namespace {
    template<typename A, typename B>
    std::vector<float> matmul_host(const A &a, const B &b, int64_t M, int64_t K, int64_t N)
    {
        std::vector<float> c(size_t(M * N), 0.f);
        for (int64_t i = 0; i < M; ++i)
            for (int64_t k = 0; k < K; ++k)
                for (int64_t j = 0; j < N; ++j)
                    c[size_t(i * N + j)] += a[size_t(i * K + k)] * b[size_t(k * N + j)];
        return c;
    }//()
}//{}


TEST_P(dl_ops, matmul)
{
    tensorf a = from({1, 2, 3, 4, 5, 6}, {2, 3});
    tensorf b = from({7, 8, 9, 10, 11, 12}, {3, 2});
    tensorf c = matmul(a, b);
    EXPECT_EQ(c.shape(), (shape_t{2, 2}));
    EXPECT_VALUES_NEAR(c, (std::vector<float>{58, 64, 139, 154}), 0.f);

    // sizes that are not multiples of the 16x16 tile
    const int64_t M = 37, K = 53, N = 29;
    tensorf x = tensorf::uniform({M, K}, -1.f, 1.f, 1, ctx);
    tensorf y = tensorf::uniform({K, N}, -1.f, 1.f, 2, ctx);
    EXPECT_VALUES_NEAR(matmul(x, y), matmul_host(x.to_host(), y.to_host(), M, K, N), 1e-4f);

    // transposed input (not contiguous)
    tensorf yt = tensorf::uniform({N, K}, -1.f, 1.f, 3, ctx);
    EXPECT_VALUES_NEAR(matmul(x, yt.t()), matmul_host(x.to_host(), yt.t().to_host(), M, K, N), 1e-4f);
    tensorf xt = tensorf::uniform({K, M}, -1.f, 1.f, 4, ctx);
    EXPECT_VALUES_NEAR(matmul(xt.t(), y), matmul_host(xt.t().to_host(), y.to_host(), M, K, N), 1e-4f);
    EXPECT_VALUES_NEAR(matmul(xt.t(), yt.t()), matmul_host(xt.t().to_host(), yt.t().to_host(), M, K, N), 1e-4f);

    // enough tiles of 64x64 for the register tiling (at least one for every compute unit),
    // with partial tiles at the edges
    {
        const int64_t M2 = 520, K2 = 70, N2 = 330;
        tensorf p = tensorf::uniform({M2, K2}, -1.f, 1.f, 5, ctx);
        tensorf q = tensorf::uniform({K2, N2}, -1.f, 1.f, 6, ctx);
        tensorf qt = tensorf::uniform({N2, K2}, -1.f, 1.f, 7, ctx);
        tensorf pt = tensorf::uniform({K2, M2}, -1.f, 1.f, 8, ctx);
        EXPECT_VALUES_NEAR(matmul(p, q), matmul_host(p.to_host(), q.to_host(), M2, K2, N2), 1e-4f);
        EXPECT_VALUES_NEAR(matmul(pt.t(), qt.t()), matmul_host(pt.t().to_host(), qt.t().to_host(), M2, K2, N2), 1e-4f);
    }

    EXPECT_EML_DEATH(matmul(a, a));
    EXPECT_EML_DEATH(matmul(from({1, 2}, {2}), a));
}//()


TEST_P(dl_ops, matmul_batch)
{
    const int64_t B = 3, M = 5, K = 18, N = 7;
    tensorf x = tensorf::uniform({B, M, K}, -1.f, 1.f, 10, ctx);
    tensorf y = tensorf::uniform({B, K, N}, -1.f, 1.f, 11, ctx);
    tensorf w = tensorf::uniform({K, N}, -1.f, 1.f, 12, ctx);

    tensorf xy = matmul(x, y);
    tensorf xw = matmul(x, w);          // the same w for every batch (linear layer)
    EXPECT_EQ(xy.shape(), (shape_t{B, M, N}));

    for (int64_t i = 0; i < B; ++i) {
        auto xi = x.select(0, i).to_host();
        EXPECT_VALUES_NEAR(xy.select(0, i), matmul_host(xi, y.select(0, i).to_host(), M, K, N), 1e-4f);
        EXPECT_VALUES_NEAR(xw.select(0, i), matmul_host(xi, w.to_host(), M, K, N), 1e-4f);
    }//-

    EXPECT_EML_DEATH(matmul(x, tensorf::zeros({2, K, N}, ctx)));

    // batched register tiling, transposed and broadcast inputs
    {
        const int64_t B2 = 3, M2 = 260, K2 = 40, N2 = 250;
        tensorf pt = tensorf::uniform({B2, K2, M2}, -1.f, 1.f, 20, ctx);
        tensorf q = tensorf::uniform({K2, N2}, -1.f, 1.f, 21, ctx);
        tensorf qt = tensorf::uniform({B2, N2, K2}, -1.f, 1.f, 22, ctx);
        tensorf pq = matmul(pt.transpose(1, 2), q), pqt = matmul(pt.transpose(1, 2), qt.transpose(1, 2));
        for (int64_t i = 0; i < B2; ++i) {
            auto pi = pt.select(0, i).t().to_host();
            EXPECT_VALUES_NEAR(pq.select(0, i), matmul_host(pi, q.to_host(), M2, K2, N2), 1e-4f);
            EXPECT_VALUES_NEAR(pqt.select(0, i), matmul_host(pi, qt.select(0, i).t().to_host(), M2, K2, N2), 1e-4f);
        }//-
    }

    // strided inputs, read without a contiguous copy: transposed batches, a narrow, an expanded matrix
    tensorf xt = tensorf::uniform({B, K, M}, -1.f, 1.f, 13, ctx);
    tensorf yt = tensorf::uniform({B, N, K}, -1.f, 1.f, 14, ctx);
    tensorf wide = tensorf::uniform({K, N + 5}, -1.f, 1.f, 15, ctx);
    tensorf row = tensorf::uniform({1, M, K}, -1.f, 1.f, 16, ctx);
    tensorf a_t = xt.transpose(1, 2), b_t = yt.transpose(1, 2);
    tensorf narrow_w = wide.narrow(1, 2, N);
    tensorf same = row.expand({B, M, K});
    for (int64_t i = 0; i < B; ++i) {
        auto ai = a_t.select(0, i).to_host();
        auto bi = b_t.select(0, i).to_host();
        EXPECT_VALUES_NEAR(matmul(a_t, b_t).select(0, i), matmul_host(ai, bi, M, K, N), 1e-4f);
        EXPECT_VALUES_NEAR(matmul(a_t, narrow_w).select(0, i), matmul_host(ai, narrow_w.to_host(), M, K, N), 1e-4f);
        EXPECT_VALUES_NEAR(matmul(same, y).select(0, i), matmul_host(row.select(0, 0).to_host(), y.select(0, i).to_host(), M, K, N), 1e-4f);
    }//-

    // K == 0: all zeros
    EXPECT_VALUES_NEAR(matmul(tensorf::empty({2, 0}, ctx), tensorf::empty({0, 3}, ctx)), (std::vector<float>(6, 0.f)), 0.f);
}//()


TEST_P(dl_ops, linear_layer)
{
    // y = relu(x @ W + b), the first piece of a network
    tensorf x = from({1, 2,  3, 4}, {2, 2});
    tensorf W = from({1, -1, 0.5f,  0, 1, -2}, {2, 3});
    tensorf b = from({0, 0, 1}, {3});
    tensorf y = relu(matmul(x, W) + b);
    EXPECT_VALUES_NEAR(y, (std::vector<float>{1, 1, 0,  3, 1, 0}), 1e-6f);
}//()
