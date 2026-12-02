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
    EXPECT_THROW(layout::contiguous({1, 2, 3, 4, 5, 6, 7, 8, 9}), std::invalid_argument);
    EXPECT_THROW(layout::contiguous({2, -1}), std::invalid_argument);
}//()


TEST(dl_layout, broadcast_shape)
{
    EXPECT_EQ(broadcast_shape({2, 3}, {3}),       (shape_t{2, 3}));
    EXPECT_EQ(broadcast_shape({2, 1}, {1, 4}),    (shape_t{2, 4}));
    EXPECT_EQ(broadcast_shape({}, {5, 2}),        (shape_t{5, 2}));
    EXPECT_EQ(broadcast_shape({4, 1, 3}, {2, 1}), (shape_t{4, 2, 3}));
    EXPECT_THROW(broadcast_shape({2, 3}, {2}), std::invalid_argument);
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
    EXPECT_THROW(a.size(2), std::invalid_argument);
    EXPECT_THROW(from({1, 2, 3}, {2, 2}), std::invalid_argument);

    EXPECT_EQ(tensorf::zeros({3}, ctx).to_host(), (std::vector<float>{0, 0, 0}));
    EXPECT_EQ(tensorf::ones({2}, ctx).to_host(),  (std::vector<float>{1, 1}));
    EXPECT_EQ(tensorf::full({2, 2}, 7.f, ctx).to_host(), (std::vector<float>(4, 7.f)));
    EXPECT_EQ(tensorf::arange(5, ctx).to_host(),  (std::vector<float>{0, 1, 2, 3, 4}));

    tensorf s = tensorf::scalar(2.5f, ctx);
    EXPECT_EQ(s.rank(), 0);
    EXPECT_EQ(s.item(), 2.5f);
    EXPECT_THROW(a.item(), std::invalid_argument);

    // empty tensors
    tensorf e = tensorf::empty({0, 3}, ctx);
    EXPECT_EQ(e.numel(), 0);
    EXPECT_TRUE(e.to_host().empty());

    tensorf undefined;
    EXPECT_FALSE(undefined.defined());
    EXPECT_THROW(undefined.data(), std::logic_error);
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
    EXPECT_THROW(a.reshape({5, -1}), std::invalid_argument);
    EXPECT_THROW(a.reshape({-1, -1}), std::invalid_argument);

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
    std::vector<float> pv = p.to_host();
    EXPECT_EQ(pv[0], 0.f);
    EXPECT_EQ(pv[1], 4.f);      // p[0][0][1] = a[0][1][0]
    EXPECT_EQ(pv[6], 1.f);      // p[1][0][0] = a[0][0][1]
    EXPECT_THROW(a.permute({0, 0, 1}), std::invalid_argument);

    tensorf n = a.narrow(1, 1, 2);      // a[:, 1:3, :]
    EXPECT_EQ(n.shape(), (shape_t{2, 2, 4}));
    EXPECT_EQ(n.to_host()[0], 4.f);
    EXPECT_EQ(n.to_host()[8], 16.f);
    EXPECT_THROW(a.narrow(1, 2, 2), std::invalid_argument);

    tensorf s = a.select(0, 1).select(0, 2);    // a[1][2]
    EXPECT_EQ(s.to_host(), (std::vector<float>{20, 21, 22, 23}));

    tensorf u = a.unsqueeze(1);
    EXPECT_EQ(u.shape(), (shape_t{2, 1, 3, 4}));
    EXPECT_TRUE(u.is_contiguous());
    EXPECT_EQ(a.unsqueeze(-1).shape(), (shape_t{2, 3, 4, 1}));
    EXPECT_EQ(u.squeeze(1).shape(), a.shape());
    EXPECT_THROW(a.squeeze(0), std::invalid_argument);

    tensorf e = from({1, 2, 3}, {3}).expand({2, 3});
    EXPECT_EQ(e.stride(0), 0);
    EXPECT_EQ(e.to_host(), (std::vector<float>{1, 2, 3, 1, 2, 3}));
    EXPECT_THROW(a.expand({3, 3, 4}), std::invalid_argument);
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
    EXPECT_THROW(b.copy_(a), std::invalid_argument);
}//()


TEST_P(dl_tensor, random)
{
    tensorf u = tensorf::uniform({100000}, -2.f, 3.f, 42, ctx);
    std::vector<float> v = u.to_host();
    double m = 0;
    for (float f : v) {
        ASSERT_GE(f, -2.f);
        ASSERT_LT(f, 3.f);
        m += f;
    }
    EXPECT_NEAR(m / double(v.size()), 0.5, 0.02);

    // same seed, same values; different seed, different values
    EXPECT_EQ(tensorf::uniform({100}, 0.f, 1.f, 42, ctx).to_host(), tensorf::uniform({100}, 0.f, 1.f, 42, ctx).to_host());
    EXPECT_NE(tensorf::uniform({100}, 0.f, 1.f, 42, ctx).to_host(), tensorf::uniform({100}, 0.f, 1.f, 43, ctx).to_host());

    tensorf n = tensorf::normal({100000}, 1.f, 2.f, 7, ctx);
    std::vector<float> nv = n.to_host();
    double mean = 0, var = 0;
    for (float f : nv) { ASSERT_TRUE(std::isfinite(f)); mean += f; }
    mean /= double(nv.size());
    for (float f : nv) var += (f - mean) * (f - mean);
    var /= double(nv.size());
    EXPECT_NEAR(mean, 1.0, 0.03);
    EXPECT_NEAR(std::sqrt(var), 2.0, 0.03);
}//()


TEST_P(dl_tensor, between_devices)
{
    // the uniform values are the same on every device (only integer operations and a power of 2)
    std::vector<float> here = tensorf::uniform({64}, 0.f, 1.f, 5, ctx).to_host();
    for (const auto &other : eml_dl_test::contexts()) {
        EXPECT_EQ(tensorf::uniform({64}, 0.f, 1.f, 5, other).to_host(), here) << other->name();

        tensorf a = from({1, 2, 3}, {3});
        tensorf b = a.to(other);
        EXPECT_EQ(b.ctx(), other);
        EXPECT_EQ(b.to_host(), (std::vector<float>{1, 2, 3}));
        if (other != ctx)
            EXPECT_THROW(a + b, std::invalid_argument);
    }
}//()


TEST_P(dl_tensor, print)
{
    EXPECT_EQ(to_string(from({1, 2, 3, 4}, {2, 2})), "tensor(2, 2) [1 2 3 4]");
    EXPECT_EQ(to_string(tensorf::zeros({20}, ctx)).substr(0, 14), "tensor(20) [0 ");
    EXPECT_NE(to_string(tensorf::zeros({20}, ctx)).find("..."), std::string::npos);
}//()
