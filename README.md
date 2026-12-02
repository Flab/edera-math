# edera-math (eml)

eml is a C++17 math library that I started in 2017.
It began with hand-written SIMD instructions. Over time I replaced them with
the LLVM/Clang vector extensions (`ext_vector_type`), so the compiler now
generates the SIMD code for each target.

Today I am picking it up again as an experiment. I am removing the direct
OpenCL and CUDA code and rewriting the deep learning parts with
[SYCL](https://www.khronos.org/sycl/), using
[AdaptiveCpp](https://github.com/AdaptiveCpp/AdaptiveCpp) as the SYCL implementation.

The library requires Clang.

## What is in it

**3D/4D geometry (`eml/geom/r4`, header-only, `#include "eml/eml.h"`)**
- Vectors `vec2`, `vec3`, `vec4` (float and int) and matrices `mat2`, `mat3`, `mat4`
- Quaternions, dual quaternions, transforms
- Points, lines, rays, axes, pivots, planes
- Circles, rectangles, triangles, spheres, bounding boxes, frustums
- 2D and 3D intersection tests
- Curves (Bézier, Hermite, Catmull-Rom) and interpolation (smoothstep)

**N-dimensional and statistics (`eml/geom/rn`, `eml/stat`)**
- N-dimensional vectors: dot, length, distance, normalize
- Basic statistics: average, variance

**Deep learning, experimental (`#include "eml/dl.h"`, needs AdaptiveCpp)**
- Caching device allocator: reuses GPU memory, because `sycl::free` waits for the device to be idle
- Device context: picks the GPU (CUDA first; set `EML_DEVICE=cuda|ocl` to choose)
- `tensor<T>`: n-dimensional tensors on the GPU, with views, broadcasting and `contiguous()`
- Operations: element-wise math (`exp`, `log`, `sqrt`, `pow`), `relu`, `sigmoid`, `tanh`,
  `softmax`, `log_softmax`, `matmul`, reductions (`sum`, `mean`, `max`, `min`, `argmax`)

## Build

```sh
# geometry only
cmake -B build -DCMAKE_CXX_COMPILER=clang++
cmake --build build && ctest --test-dir build

# with deep learning
cmake -B build -DCMAKE_CXX_COMPILER=clang++ -DEML_BUILD_DL=ON \
      -DAdaptiveCpp_DIR=<adaptivecpp>/lib/cmake/AdaptiveCpp
cmake --build build && ctest --test-dir build
```

Tests use GoogleTest, which CMake downloads. With deep learning enabled, the
tensor tests run on every GPU found.

## To-do

- [ ] Autograd: computation graph, `backward()`, gradients for every tensor operation
- [ ] Layers: `Linear`, weight initialization
- [ ] Losses: MSE, cross-entropy
- [ ] Optimizers: SGD, Adam
- [ ] End-to-end example: train a small MLP on the GPU
- [ ] Later: convolutions, dropout, batch norm, saving and loading models, dataset loading
- [ ] API documentation (Doxygen)

## License

MIT, see [LICENSE.md](LICENSE.md).
