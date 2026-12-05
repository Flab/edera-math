//
// Created by Fabio Gagliardi on 12/2/2026.
//
// dl/allocator.h and dl/context.h
//

#include "dl_test_utils.h"

#include <cstdint>

using namespace eml::dl;


TEST(dl_allocator, round_size)
{
    EXPECT_EQ(caching_allocator::round_size(0),    512u);
    EXPECT_EQ(caching_allocator::round_size(1),    512u);
    EXPECT_EQ(caching_allocator::round_size(512),  512u);
    EXPECT_EQ(caching_allocator::round_size(513),  1024u);
    EXPECT_EQ(caching_allocator::round_size(1u << 20), 1u << 20);

    // over 1 MiB: 4 steps for each power of 2
    const size_t mib = size_t(1) << 20;
    EXPECT_EQ(caching_allocator::round_size(mib + 1),          mib + mib / 4);
    EXPECT_EQ(caching_allocator::round_size(3 * mib),          3 * mib);
    EXPECT_EQ(caching_allocator::round_size(100 * mib + 1),    112 * mib);

    // the waste is less than 25%
    for (size_t b = 1; b < (size_t(1) << 30); b = b * 3 + 7)
        EXPECT_LT(double(caching_allocator::round_size(b) - b), 0.25 * double(b) + 512.0) << b;
}//()


TEST(dl_context, select_device)
{
    // sycl::gpu_selector_v can choose the integrated GPU: CUDA and HIP must come first
    sycl::device d = select_device();
    for (const auto &other : sycl::device::get_devices())
        EXPECT_GE(device_score(d), device_score(other));

    EXPECT_TRUE(default_context()->queue().is_in_order());
}//()



TEST(dl_context, static_context_exits_cleanly)
{
    // a static context that used CUDA crashed at exit: its sycl::free ran after the cleanup of CUDA.
    // the test runs in a new process (threadsafe: the binary is executed again)
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT({
        static context_ptr c = context::create(select_device());
        tensorf t = tensorf::ones({1000}, c);
        tensorf u = t * 2.f;                       // a block in use and one in the cache at exit
        if (sum(u).item() == 2000.f)
            std::exit(0);
        std::exit(1);
    }, ::testing::ExitedWithCode(0), "");
}//()



class dl_allocator_device : public eml_dl_test::on_device {};
EML_DL_DEVICE_TESTS(dl_allocator_device);


TEST_P(dl_allocator_device, reuse_without_free)
{
    caching_allocator a{sycl::queue{ctx->device(), sycl::property::queue::in_order{}}};

    void *p = a.allocate(1000);
    EXPECT_EQ(a.stats().bytes_in_use, 1024u);
    a.deallocate(p, 1000);
    EXPECT_EQ(a.stats().bytes_in_use, 0u);
    EXPECT_EQ(a.stats().bytes_cached, 1024u);

    // the same size class gets the same block back, without a new device allocation
    void *q = a.allocate(600);
    EXPECT_EQ(q, p);
    EXPECT_EQ(a.stats().device_allocations, 1u);
    EXPECT_EQ(a.stats().cache_hits, 1u);

    // a different size class makes a new block
    void *r = a.allocate(5000);
    EXPECT_NE(r, p);
    EXPECT_EQ(a.stats().device_allocations, 2u);

    a.deallocate(q, 600);
    a.deallocate(r, 5000);
    a.deallocate(nullptr, 0);

    a.empty_cache();
    EXPECT_EQ(a.stats().bytes_cached, 0u);
    EXPECT_EQ(a.stats().bytes_in_use, 0u);
}//()


TEST_P(dl_allocator_device, alignment)
{
    // OpenMP gives 64 bytes with malloc_device: the allocator gives 256 everywhere
    caching_allocator a{sycl::queue{ctx->device(), sycl::property::queue::in_order{}}};
    for (size_t b : {1u, 100u, 777u, 4096u, 100000u, 3000000u}) {
        void *p = a.allocate(b);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(p) % caching_allocator::alignment, 0u);
        a.deallocate(p, b);
    }//-
}//()


TEST_P(dl_allocator_device, temporaries_use_the_cache)
{
    // many operations with temporaries: after the first iteration there are no new device allocations
    tensorf x = tensorf::ones({1000}, ctx);
    tensorf y = x * 2.f + 1.f;
    auto step = [&]{ y = (y - 1.f) * 0.5f + x * 2.f; };   // = y while y == 3

    // the first step makes the blocks for the temporaries alive at the same time
    step();
    size_t before = ctx->allocator().stats().device_allocations;

    for (int i = 0; i < 100; ++i)
        step();

    EXPECT_EQ(ctx->allocator().stats().device_allocations, before);
    EXPECT_GE(ctx->allocator().stats().cache_hits, 200u);
    EXPECT_VALUES_NEAR(y.narrow(0, 0, 3), (std::vector<float>{3, 3, 3}), 1e-6f);
}//()


TEST_P(dl_allocator_device, reuse_is_ordered)
{
    // a block freed while its kernel is still queued is reused by the next tensor:
    // the in-order queue runs the new work after the old one, so the values are right
    tensorf keep;
    for (int i = 0; i < 20; ++i) {
        tensorf tmp = tensorf::full({1 << 16}, float(i), ctx) * 3.f;   // freed at the end of the iteration
        keep = tmp + 1.f;
    }//-
    auto v = keep.to_host();
    for (float f : v)
        ASSERT_EQ(f, 58.f);
}//()


TEST_P(dl_allocator_device, out_of_memory_releases_the_cache)
{
    caching_allocator a{sycl::queue{ctx->device(), sycl::property::queue::in_order{}}};
    void *p = a.allocate(4096);
    a.deallocate(p, 4096);
    EXPECT_GT(a.stats().bytes_cached, 0u);

    // an impossible request gives nullptr after having released the cache
    EXPECT_EQ(a.try_allocate(size_t(1) << 60), nullptr);
    EXPECT_EQ(a.stats().bytes_cached, 0u);

    // the error of the failed allocation was removed: a wait does not find it (it would abort)
    ctx->wait();
    void *q = a.allocate(4096);
    EXPECT_NE(q, nullptr);
    a.deallocate(q, 4096);

    // allocate() aborts when the memory is not there
    EXPECT_EML_DEATH(a.allocate(size_t(1) << 60));
}//()
