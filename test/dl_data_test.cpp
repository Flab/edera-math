//
// Created by Fabio Gagliardi on 12/4/2026.
//
// dl/serialize.h and dl/data.h
//

#include "dl_test_utils.h"

#include <cstdio>
#include <filesystem>
#include <fstream>

using namespace eml::dl;


class dl_data : public eml_dl_test::on_device
{
protected:
    /// a file in the temporary folder, removed at the end of the test
    std::string temp(const std::string &_name)
    {
        std::string p = (std::filesystem::temp_directory_path() /
                         ("eml_dl_test_" + std::to_string(GetParam()) + "_" + _name)).string();
        m_files.push_back(p);
        return p;
    }//()

    void TearDown() override
    {
        for (const std::string &f : m_files)
            std::remove(f.c_str());
    }//()

    std::vector<std::string> m_files;
};//[]
EML_DL_DEVICE_TESTS(dl_data);



//----SAVE AND LOAD

TEST_P(dl_data, save_and_load_module)
{
    auto make = [&](uint64_t _seed){
        auto net = make_ref<Sequential<float>>();
        net->emplace<Linear<float>>(3, 5, true, ctx, _seed);
        net->emplace<BatchNorm<float>>(5, 0.1f, 1e-5f, ctx);
        net->emplace<Linear<float>>(5, 2, true, ctx, _seed + 1);
        return net;
    };

    auto a = make(1);
    // the running statistics change after a forward in training
    (*a)(varf{tensorf::normal({8, 3}, 1.f, 2.f, 3, ctx)});
    std::string path = temp("model.eml");
    ASSERT_TRUE(save(*a, path.c_str()));

    auto b = make(100);
    EXPECT_FALSE(allclose(a->parameters()[0].value(), b->parameters()[0].value()));
    ASSERT_TRUE(load(*b, path.c_str()));
    for (size_t i = 0; i < a->parameters().size(); ++i)
        EXPECT_TRUE(allclose(a->parameters()[i].value(), b->parameters()[i].value(), 0.f, 0.f)) << i;
    for (size_t i = 0; i < a->named_buffers().size(); ++i)
        EXPECT_TRUE(allclose(a->named_buffers()[i].value, b->named_buffers()[i].value, 0.f, 0.f)) << i;

    // the same outputs in evaluation
    a->eval();
    b->eval();
    no_grad_guard ng;
    varf x{tensorf::normal({4, 3}, 0.f, 1.f, 5, ctx)};
    EXPECT_TRUE(allclose((*a)(x).value(), (*b)(x).value(), 0.f, 0.f));
}//()


TEST_P(dl_data, load_errors)
{
    std::string path = temp("small.eml");
    Linear<float> small{2, 2, true, ctx, 1};
    ASSERT_TRUE(save(small, path.c_str()));

    // a file that does not match: false, and the module is not changed
    Linear<float> other{3, 2, true, ctx, 1};
    std::vector<float> before = eml_dl_test::host(other.weight.value());
    EXPECT_FALSE(load(other, path.c_str()));                        // shape
    EXPECT_EQ(eml_dl_test::host(other.weight.value()), before);

    Linear<float> nobias{2, 2, false, ctx, 1};
    EXPECT_FALSE(load(nobias, path.c_str()));                       // value not used
    EXPECT_TRUE(load(nobias, path.c_str(), false));

    if (ctx->has_fp64()) {
        Linear<double> dbl{2, 2, true, ctx, 1};
        EXPECT_FALSE(load(dbl, path.c_str()));                      // type
    }

    array_t<saved_tensor> file;
    EXPECT_TRUE(load_tensors(path.c_str(), file));
    EXPECT_EQ(file.size(), 2u);

    std::string bad = temp("bad.eml");
    std::ofstream{bad} << "not a model";
    EXPECT_FALSE(load_tensors(bad.c_str(), file));
    EXPECT_FALSE(load_tensors(temp("missing.eml").c_str(), file));

    // truncated
    std::string cut = temp("cut.eml");
    {
        std::ifstream in{path, std::ios::binary};
        std::string all{std::istreambuf_iterator<char>(in), {}};
        std::ofstream{cut, std::ios::binary} << all.substr(0, all.size() - 3);
    }
    EXPECT_FALSE(load_tensors(cut.c_str(), file));
    EXPECT_FALSE(save(small, "/this/folder/does/not/exist.eml"));
}//()



//----DATASETS

TEST_P(dl_data, csv)
{
    std::string path = temp("data.csv");
    std::ofstream{path} << "a,b,label\n1,2,0\n3.5,-4,1\r\n\n5,6,2\n";

    dataset<float> d;
    ASSERT_TRUE(read_csv(path.c_str(), d, -1, true));
    EXPECT_EQ(d.size(), 3);
    EXPECT_EQ(d.sample_shape, (shape_t{2}));
    EXPECT_EQ(d.features, (std::vector<float>{1, 2, 3.5f, -4, 5, 6}));
    EXPECT_EQ(d.labels, (std::vector<int64_t>{0, 1, 2}));

    // label in the first column, regression labels
    dataset<float, float> r;
    ASSERT_TRUE(read_csv(path.c_str(), r, 0, true));
    EXPECT_EQ(r.labels, (std::vector<float>{1, 3.5f, 5}));

    std::string wrong = temp("wrong.csv");
    std::ofstream{wrong} << "1,2,3\n4,5\n";
    EXPECT_FALSE(read_csv(wrong.c_str(), d));
    std::ofstream{wrong} << "1,x,3\n";
    EXPECT_FALSE(read_csv(wrong.c_str(), d));
    EXPECT_FALSE(read_csv(temp("missing.csv").c_str(), d));
    EXPECT_EQ(d.size(), 3);                                         // not changed by the failures
}//()


TEST_P(dl_data, idx_mnist)
{
    auto be32 = [](std::ofstream &_o, uint32_t _v){
        char b[4] = {char(_v >> 24), char(_v >> 16), char(_v >> 8), char(_v)};
        _o.write(b, 4);
    };
    std::string img = temp("images.idx"), lab = temp("labels.idx");
    {
        std::ofstream o{img, std::ios::binary};
        be32(o, 0x00000803); be32(o, 2); be32(o, 2); be32(o, 3);
        for (int i = 0; i < 12; ++i)
            o.put(char(uint8_t(i * 20)));
    }
    {
        std::ofstream o{lab, std::ios::binary};
        be32(o, 0x00000801); be32(o, 2);
        o.put(7); o.put(3);
    }

    dataset<float> d;
    ASSERT_TRUE(read_mnist(img.c_str(), lab.c_str(), d));
    EXPECT_EQ(d.size(), 2);
    EXPECT_EQ(d.sample_shape, (shape_t{1, 2, 3}));
    EXPECT_EQ(d.labels, (std::vector<int64_t>{7, 3}));
    EXPECT_FLOAT_EQ(d.features[11], 220.f / 255.f);

    EXPECT_FALSE(read_mnist(lab.c_str(), img.c_str(), d));
}//()


TEST_P(dl_data, loader)
{
    dataset<float> d;
    d.sample_shape = {2};
    for (int i = 0; i < 10; ++i) {
        d.features.push_expand(float(i));
        d.features.push_expand(float(-i));
        d.labels.push_expand(i);
    }//-

    // in order, last batch smaller
    data_loader<float> in_order{d, 4, false, 0, false, ctx};
    EXPECT_EQ(in_order.size(), 3);
    std::vector<int64_t> seen;
    for (auto b : in_order) {
        EXPECT_EQ(b.x.size(1), 2);
        auto x = b.x.to_host();
        auto y = b.y.to_host();
        for (size_t k = 0; k < y.size(); ++k) {
            EXPECT_FLOAT_EQ(x[2 * k], float(y[k]));         // the features follow their label
            seen.push_back(y[k]);
        }//--
    }//-
    EXPECT_EQ(seen, (std::vector<int64_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}));

    // shuffled: every sample once, another order at every epoch
    data_loader<float> sh{d, 3, true, 42, true, ctx};
    EXPECT_EQ(sh.size(), 3);
    std::vector<std::vector<int64_t>> epochs;
    for (int e = 0; e < 2; ++e) {
        std::vector<int64_t> order;
        for (auto b : sh)
            for (int64_t y : b.y.to_host())
                order.push_back(y);
        EXPECT_EQ(order.size(), 9u);
        std::vector<int64_t> s = order;
        std::sort(s.begin(), s.end());
        EXPECT_TRUE(std::adjacent_find(s.begin(), s.end()) == s.end());
        epochs.push_back(order);
    }//-
    EXPECT_NE(epochs[0], epochs[1]);

    auto [train, test] = d.split(0.8, 1);
    EXPECT_EQ(train.size(), 8);
    EXPECT_EQ(test.size(), 2);

    dataset<float> s = d;
    auto [mu, sd] = s.standardize();
    EXPECT_FLOAT_EQ(mu[0], 4.5f);
    double m = 0;
    for (int i = 0; i < 10; ++i)
        m += s.features[size_t(2 * i)];
    EXPECT_NEAR(m, 0.0, 1e-5);

    dataset<float> bad = d;
    bad.labels.pop();
    EXPECT_EML_DEATH((data_loader<float>{bad, 2, false, 0, false, ctx}));
}//()
