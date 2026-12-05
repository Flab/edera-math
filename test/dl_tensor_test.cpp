//
// Created by Fabio Gagliardi on 12/2/2026.
//
// tensor.h: creation, data, views
//

#include "dl_test_utils.h"

#include <cmath>
#include <numeric>

using namespace eml::dl;


TEST(dl_layout, contiguous)
{
    layout l = layout::contiguous({2, 3, 4});
    EXPECT_EQ(l.rank, 3);
    EXPECT_EQ(l.strides[0], 12);
    EXPECT_EQ(l.strides[1], 4);
    EXPECT_EQ(l.strides[2], 1);
    EXPECT_EQ(l.numel(), 24);
    EXPECT_TRUE(l.is_contiguous());
    for (int64_t i = 0; i < 24; ++i)
        EXPECT_EQ(l.offset_of(i), i);

    EXPECT_EQ(layout::contiguous({}).numel(), 1);       // scalar
    EXPECT_EML_DEATH(layout::contiguous({1, 2, 3, 4, 5, 6, 7, 8, 9}));
    EXPECT_EML_DEATH(layout::contiguous({2, -1}));
}//()


TEST(dl_layout, broadcast_shape)
{
    EXPECT_EQ(broadcast_shape({2, 3}, {3}),       (shape_t{2, 3}));
    EXPECT_EQ(broadcast_shape({2, 1}, {1, 4}),    (shape_t{2, 4}));
    EXPECT_EQ(broadcast_shape({}, {5, 2}),        (shape_t{5, 2}));
    EXPECT_EQ(broadcast_shape({4, 1, 3}, {2, 1}), (shape_t{4, 2, 3}));
    EXPECT_EML_DEATH(broadcast_shape({2, 3}, {2}));
}//()


TEST(dl_indexing, divider)
{
    // the magic number division against the real one: small and large divisors, numerators up to 2^31 - 1
    std::vector<uint32_t> divisors;
    for (uint32_t d = 1; d <= 1100; ++d)
        divisors.push_back(d);
    for (uint32_t d : {4096u, 65535u, 65536u, 65537u, 1000003u, 784u * 512u, (1u << 30) + 3u, (1u << 31) - 1u})
        divisors.push_back(d);

    std::vector<uint32_t> numerators;
    for (uint32_t n = 0; n < 3000; ++n)
        numerators.push_back(n);
    uint64_t x = 1;
    for (int i = 0; i < 2000; ++i) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        numerators.push_back(uint32_t(x >> 33));                 // [0, 2^31)
    }//-
    for (uint32_t n : {(1u << 31) - 1u, (1u << 31) - 2u, 1u << 30})
        numerators.push_back(n);

    for (uint32_t d : divisors) {
        detail::int_divider div{d};
        for (uint32_t n : numerators)
            ASSERT_EQ(div.div(n), n / d) << n << " / " << d;
    }//-
}//()


namespace {

    /// a view of a contiguous layout with the dimensions in the order _perm
    layout permuted(const layout &_l, std::initializer_list<int> _perm)
    {
        layout p = _l;
        int d = 0;
        for (int k : _perm) {
            p.dims[d] = _l.dims[k];
            p.strides[d] = _l.strides[k];
            ++d;
        }//-
        return p;
    }//()

    /// the positions of the plan for every element, with every specialization that can serve its rank,
    /// against layout::offset_of
    template<int N> void expect_plan_matches(const layout *const (&_ls)[N])
    {
        detail::strided_plan<N> p = detail::make_plan(_ls);
        for (int64_t i = 0; i < p.numel; ++i) {
            detail::offsets<N> any = p.template at<max_rank>(uint32_t(i));
            detail::offsets<N> big = p.at64(i);
            for (int k = 0; k < N; ++k) {
                const int64_t want = _ls[k]->offset_of(i);
                ASSERT_EQ(any.v[k], want) << "element " << i << " operand " << k;
                ASSERT_EQ(big.v[k], want) << "element " << i << " operand " << k;
                if (p.rank == 1) ASSERT_EQ(p.template at<1>(uint32_t(i)).v[k], want);
                if (p.rank == 2) ASSERT_EQ(p.template at<2>(uint32_t(i)).v[k], want);
                if (p.rank == 3) ASSERT_EQ(p.template at<3>(uint32_t(i)).v[k], want);
            }//--
        }//-
    }//()

}//{}


TEST(dl_indexing, plan)
{
    // contiguous, also with dimensions of size 1: one dimension
    layout c = layout::contiguous({2, 1, 3, 4});
    const layout *one[1] = {&c};
    EXPECT_EQ(detail::make_plan(one).rank, 1);
    expect_plan_matches(one);

    // a transposed matrix: two dimensions. with a contiguous output too
    layout m = layout::contiguous({4, 3});
    layout t = permuted(m, {1, 0});
    layout out = layout::contiguous({3, 4});
    const layout *tr[2] = {&out, &t};
    EXPECT_EQ(detail::make_plan(tr).rank, 2);
    expect_plan_matches(tr);

    // a bias broadcast over the rows: (5, 6) + (6) expanded, two dimensions
    layout x = layout::contiguous({5, 6});
    layout bias = layout::contiguous({5, 6});
    bias.strides[0] = 0;
    const layout *bb[2] = {&x, &bias};
    EXPECT_EQ(detail::make_plan(bb).rank, 2);
    expect_plan_matches(bb);

    // the last two dimensions of a narrow view merge, the first does not: two dimensions, with an offset
    layout big = layout::contiguous({3, 5, 4});
    layout nr = big;
    nr.dims[0] = 2;
    nr.offset = 20;                     // big[1:3, :, :] ...
    nr.dims[2] = 3;                     // ... [:, :, 0:3]
    const layout *na[1] = {&nr};
    EXPECT_EQ(detail::make_plan(na).rank, 2);
    expect_plan_matches(na);

    // a permutation can leave dimensions that still merge: (4, 2, 3) with strides (1, 12, 4) is 2D
    layout r2 = permuted(layout::contiguous({2, 3, 4}), {2, 0, 1});
    const layout *p2[1] = {&r2};
    EXPECT_EQ(detail::make_plan(p2).rank, 2);
    expect_plan_matches(p2);

    // rank 3 and the general path (rank 5): the order reversed, nothing merges
    layout r3 = permuted(layout::contiguous({2, 3, 4}), {2, 1, 0});
    const layout *p3[1] = {&r3};
    EXPECT_EQ(detail::make_plan(p3).rank, 3);
    expect_plan_matches(p3);

    layout r5 = permuted(layout::contiguous({2, 3, 2, 4, 3}), {4, 3, 2, 1, 0});
    layout r5c = layout::contiguous({3, 4, 2, 3, 2});
    const layout *p5[2] = {&r5c, &r5};
    EXPECT_EQ(detail::make_plan(p5).rank, 5);
    expect_plan_matches(p5);

    // a scalar and an empty tensor
    layout s = layout::contiguous({});
    const layout *ps[1] = {&s};
    EXPECT_EQ(detail::make_plan(ps).rank, 1);
    EXPECT_EQ(detail::make_plan(ps).numel, 1);
    expect_plan_matches(ps);
    layout e = layout::contiguous({3, 0});
    const layout *pe[1] = {&e};
    EXPECT_EQ(detail::make_plan(pe).numel, 0);
}//()



class dl_tensor : public eml_dl_test::on_device {};
EML_DL_DEVICE_TESTS(dl_tensor);


TEST_P(dl_tensor, create)
{
    tensorf a = from({1, 2, 3, 4, 5, 6}, {2, 3});
    EXPECT_TRUE(a.defined());
    EXPECT_EQ(a.rank(), 2);
    EXPECT_EQ(a.size(0), 2);
    EXPECT_EQ(a.size(-1), 3);
    EXPECT_EQ(a.numel(), 6);
    EXPECT_EQ(a.to_host(), (std::vector<float>{1, 2, 3, 4, 5, 6}));
    EXPECT_EML_DEATH(a.size(2));
    EXPECT_EML_DEATH(from({1, 2, 3}, {2, 2}));

    EXPECT_EQ(tensorf::zeros({3}, ctx).to_host(), (std::vector<float>{0, 0, 0}));
    EXPECT_EQ(tensorf::ones({2}, ctx).to_host(),  (std::vector<float>{1, 1}));
    EXPECT_EQ(tensorf::full({2, 2}, 7.f, ctx).to_host(), (std::vector<float>(4, 7.f)));
    EXPECT_EQ(tensorf::arange(5, ctx).to_host(),  (std::vector<float>{0, 1, 2, 3, 4}));

    tensorf s = tensorf::scalar(2.5f, ctx);
    EXPECT_EQ(s.rank(), 0);
    EXPECT_EQ(s.item(), 2.5f);
    EXPECT_EML_DEATH(a.item());

    // empty tensors
    tensorf e = tensorf::empty({0, 3}, ctx);
    EXPECT_EQ(e.numel(), 0);
    EXPECT_TRUE(e.to_host().empty());

    tensorf undefined;
    EXPECT_FALSE(undefined.defined());
    EXPECT_EML_DEATH(undefined.data());
}//()


TEST_P(dl_tensor, other_types)
{
    tensor<int32_t> i = tensor<int32_t>::from_host({1, -2, 3}, {3}, ctx);
    EXPECT_EQ((i * 2).to_host(), (std::vector<int32_t>{2, -4, 6}));

    if (ctx->has_fp64()) {
        tensord d = tensord::from_host({1.0, 2.0}, {2}, ctx);
        EXPECT_DOUBLE_EQ(sum(d * d).item(), 5.0);
    }
}//()


TEST_P(dl_tensor, copy_shares_clone_does_not)
{
    tensorf a = from({1, 2, 3}, {3});
    tensorf b = a;
    tensorf c = a.clone();
    EXPECT_TRUE (b.shares_storage(a));
    EXPECT_FALSE(c.shares_storage(a));

    a.fill(9.f);
    EXPECT_EQ(b.to_host(), (std::vector<float>{9, 9, 9}));
    EXPECT_EQ(c.to_host(), (std::vector<float>{1, 2, 3}));
}//()


TEST_P(dl_tensor, reshape)
{
    tensorf a = tensorf::arange(12, ctx);
    tensorf r = a.reshape({3, -1});
    EXPECT_EQ(r.shape(), (shape_t{3, 4}));
    EXPECT_TRUE(r.shares_storage(a));                       // view
    EXPECT_EQ(a.reshape({2, 2, 3}).shape(), (shape_t{2, 2, 3}));
    EXPECT_EQ(a.flatten().shape(), (shape_t{12}));
    EXPECT_EML_DEATH(a.reshape({5, -1}));
    EXPECT_EML_DEATH(a.reshape({-1, -1}));

    // not contiguous: a copy with the transposed order
    tensorf t = r.t();
    EXPECT_FALSE(t.is_contiguous());
    tensorf f = t.reshape({12});
    EXPECT_FALSE(f.shares_storage(a));
    EXPECT_EQ(f.to_host(), (std::vector<float>{0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11}));
}//()


TEST_P(dl_tensor, views)
{
    tensorf a = tensorf::arange(24, ctx).reshape({2, 3, 4});

    tensorf p = a.permute({2, 0, 1});
    EXPECT_EQ(p.shape(), (shape_t{4, 2, 3}));
    auto pv = p.to_host();
    EXPECT_EQ(pv[0], 0.f);
    EXPECT_EQ(pv[1], 4.f);      // p[0][0][1] = a[0][1][0]
    EXPECT_EQ(pv[6], 1.f);      // p[1][0][0] = a[0][0][1]
    EXPECT_EML_DEATH(a.permute({0, 0, 1}));

    tensorf n = a.narrow(1, 1, 2);      // a[:, 1:3, :]
    EXPECT_EQ(n.shape(), (shape_t{2, 2, 4}));
    EXPECT_EQ(n.to_host()[0], 4.f);
    EXPECT_EQ(n.to_host()[8], 16.f);
    EXPECT_EML_DEATH(a.narrow(1, 2, 2));

    tensorf s = a.select(0, 1).select(0, 2);    // a[1][2]
    EXPECT_EQ(s.to_host(), (std::vector<float>{20, 21, 22, 23}));

    tensorf u = a.unsqueeze(1);
    EXPECT_EQ(u.shape(), (shape_t{2, 1, 3, 4}));
    EXPECT_TRUE(u.is_contiguous());
    EXPECT_EQ(a.unsqueeze(-1).shape(), (shape_t{2, 3, 4, 1}));
    EXPECT_EQ(u.squeeze(1).shape(), a.shape());
    EXPECT_EML_DEATH(a.squeeze(0));

    tensorf e = from({1, 2, 3}, {3}).expand({2, 3});
    EXPECT_EQ(e.stride(0), 0);
    EXPECT_EQ(e.to_host(), (std::vector<float>{1, 2, 3, 1, 2, 3}));
    EXPECT_EML_DEATH(a.expand({3, 3, 4}));
}//()


TEST_P(dl_tensor, write_through_views)
{
    tensorf a = tensorf::zeros({3, 4}, ctx);

    // fill of a non contiguous view changes only the column
    a.narrow(1, 2, 1).fill(5.f);
    // copy_ into the transpose
    tensorf b = tensorf::zeros({4, 3}, ctx);
    b.t().copy_(tensorf::arange(12, ctx).reshape({3, 4}));

    EXPECT_EQ(a.to_host(), (std::vector<float>{0, 0, 5, 0,  0, 0, 5, 0,  0, 0, 5, 0}));
    EXPECT_EQ(b.to_host(), (std::vector<float>{0, 4, 8,  1, 5, 9,  2, 6, 10,  3, 7, 11}));
    EXPECT_EML_DEATH(b.copy_(a));
}//()


TEST_P(dl_tensor, strided_kernels)
{
    // every specialization of the strided indexing on the device, against the values computed on the host
    tensorf a = tensorf::arange(240, ctx).reshape({2, 3, 2, 4, 5});
    tensorf p5 = a.permute({4, 3, 2, 1, 0});                        // rank 5 after the merge: general path
    tensorf p3 = a.reshape({6, 8, 5}).permute({2, 1, 0});           // rank 3
    tensorf p2 = a.reshape({48, 5}).t();                             // rank 2
    for (const tensorf *v : {&p5, &p3, &p2}) {
        std::vector<float> want;
        for (float x : eml_dl_test::host(v->contiguous()))
            want.push_back(2.f * x + 1.f);
        EXPECT_VALUES_NEAR(*v * 2.f + 1.f, want, 0.f);             // map on a view
        EXPECT_VALUES_NEAR(v->clone(), eml_dl_test::host(v->contiguous()), 0.f);
    }//-

    // zip with broadcast on both sides: (5, 1, 4) + (3, 1)
    tensorf x = tensorf::arange(20, ctx).reshape({5, 1, 4});
    tensorf y = tensorf::arange(3, ctx).reshape({3, 1}) * 100.f;
    std::vector<float> want;
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 4; ++k)
                want.push_back(float(i * 4 + k) + 100.f * float(j));
    EXPECT_VALUES_NEAR(x + y, want, 0.f);

    // in place on a transposed destination, with a broadcast source
    tensorf m = tensorf::zeros({4, 3}, ctx);
    tensorf mt = m.t();                                               // (3, 4) view
    mt += from({1, 2, 3, 4}, {4});
    mt += tensorf::ones({3, 4}, ctx);
    EXPECT_VALUES_NEAR(m, (std::vector<float>{2, 2, 2,  3, 3, 3,  4, 4, 4,  5, 5, 5}), 0.f);

    // contiguous in place
    tensorf c = tensorf::ones({2, 3}, ctx);
    c += from({1, 2, 3, 4, 5, 6}, {2, 3});
    EXPECT_VALUES_NEAR(c, (std::vector<float>{2, 3, 4, 5, 6, 7}), 0.f);
}//()


TEST_P(dl_tensor, random)
{
    tensorf u = tensorf::uniform({100000}, -2.f, 3.f, 42, ctx);
    auto v = u.to_host();
    double m = 0;
    for (float f : v) {
        ASSERT_GE(f, -2.f);
        ASSERT_LT(f, 3.f);
        m += f;
    }//-
    EXPECT_NEAR(m / double(v.size()), 0.5, 0.02);

    // same seed, same values; different seed, different values
    EXPECT_EQ(tensorf::uniform({100}, 0.f, 1.f, 42, ctx).to_host(), tensorf::uniform({100}, 0.f, 1.f, 42, ctx).to_host());
    EXPECT_NE(tensorf::uniform({100}, 0.f, 1.f, 42, ctx).to_host(), tensorf::uniform({100}, 0.f, 1.f, 43, ctx).to_host());

    tensorf n = tensorf::normal({100000}, 1.f, 2.f, 7, ctx);
    auto nv = n.to_host();
    double mean = 0, var = 0;
    for (float f : nv) { ASSERT_TRUE(std::isfinite(f)); mean += f; }//-
    mean /= double(nv.size());
    for (float f : nv) var += (f - mean) * (f - mean);
    var /= double(nv.size());
    EXPECT_NEAR(mean, 1.0, 0.03);
    EXPECT_NEAR(std::sqrt(var), 2.0, 0.03);
}//()


TEST_P(dl_tensor, between_devices)
{
    // the uniform values are the same on every device (only integer operations and a power of 2)
    auto here = tensorf::uniform({64}, 0.f, 1.f, 5, ctx).to_host();
    for (const auto &other : eml_dl_test::contexts()) {
        EXPECT_EQ(tensorf::uniform({64}, 0.f, 1.f, 5, other).to_host(), here) << other->name().c_str();

        tensorf a = from({1, 2, 3}, {3});
        tensorf b = a.to(other);
        EXPECT_EQ(b.ctx(), other);
        EXPECT_EQ(b.to_host(), (std::vector<float>{1, 2, 3}));
        if (other != ctx)
            EXPECT_EML_DEATH(a + b);
    }//-
}//()


TEST_P(dl_tensor, print)
{
    EXPECT_STREQ(to_string(from({1, 2, 3, 4}, {2, 2})).c_str(), "tensor(2, 2) [1 2 3 4]");
    std::string big = to_string(tensorf::zeros({20}, ctx)).c_str();
    EXPECT_EQ(big.substr(0, 14), "tensor(20) [0 ");
    EXPECT_NE(big.find("..."), std::string::npos);
}//()
