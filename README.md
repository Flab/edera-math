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

**Deep learning, experimental (`eml/dl`, `#include "eml/dl.h"`, needs AdaptiveCpp)**
- Caching device allocator: reuses GPU memory, because `sycl::free` waits for the device to be idle
- Device context: picks the GPU (CUDA first; set `EML_DEVICE=cuda|ocl` to choose)
- `tensor<T>`: n-dimensional tensors on the GPU, with views, broadcasting and `contiguous()`
- Operations: element-wise math (`exp`, `log`, `sqrt`, `pow`), `relu`, `sigmoid`, `tanh`,
  `softmax`, `log_softmax`, `matmul`, reductions (`sum`, `mean`, `max`, `min`, `argmax`)
- Autograd: `var<T>` records the operations, `backward()` computes the gradients on the GPU
  (`no_grad_guard` turns it off)
- Layers: `Linear`, `Conv2d`, `MaxPool2d`, `GlobalAvgPool2d`, `BatchNorm`, `Dropout`, activations,
  `Flatten`, `Sequential`; weight initialization (LeCun, Xavier, Kaiming)
- Losses: MSE, L1, cross-entropy, NLL, binary cross-entropy with logits
- Optimizers: SGD (momentum, Nesterov, weight decay), Adam and AdamW, gradient clipping
- Saving and loading models (parameters and batch norm statistics)
- Datasets: CSV and IDX (MNIST) readers, train/test split, standardization, shuffled batches
- GPU performance: register-tiled `matmul` that reads transposed and broadcast inputs without copies;
  element-wise kernels on strided tensors with merged dimensions and 32-bit division by
  precomputed constants; the parameters of an optimizer live in one device buffer and a step
  is a single fused kernel

The deep learning part does not use the containers of the C++ standard library: it uses
my container library [edera](https://github.com/Flab/edera-containers) (CMake downloads it),
plus its own shared pointer, function wrapper and random generator. Like edera, it never
throws: a wrong argument prints a message and aborts, while the functions that read or
write files return `false` when the file is missing or does not match.

The headers in `eml/dl`:

| File | Content |
|---|---|
| `core.h` | errors, `ref_ptr`, `unique_fn`, random numbers, `shape_t` |
| `allocator.h`, `context.h` | device memory and GPU selection |
| `indexing.h` | layout in memory, fast indexing of strided tensors in the kernels |
| `tensor.h`, `tensor_ops.h` | tensors and their operations |
| `conv_ops.h` | convolution and pooling kernels |
| `autograd.h` | `var<T>`, the computation graph and the gradients |
| `nn.h` | layers and weight initialization |
| `loss.h`, `optim.h` | losses and optimizers |
| `serialize.h`, `data.h` | model files and datasets |

A small example that trains an MLP on the GPU is in [examples/mlp.cpp](examples/mlp.cpp):

```cpp
Sequential<float> net;
net.emplace<Linear<float>>(2, 64);
net.emplace<ReLU<float>>();
net.emplace<Linear<float>>(64, 3);

Adam<float> opt{net.parameters(), 0.01f};
for (auto b : data_loader<float>{train, 64}) {
    opt.zero_grad();
    var<float> loss = cross_entropy(net(var<float>{b.x}), b.y);
    loss.backward();
    opt.step();
}
```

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

Tests use GoogleTest, which CMake downloads; with deep learning enabled CMake also
downloads edera. With deep learning enabled, the
deep learning tests run on every GPU found; every gradient is checked against
a numerical one.

The example is built with deep learning enabled:

```sh
./build/examples/eml_mlp_example        # EML_DEVICE=cuda|ocl chooses the GPU
```

The benchmarks of the deep learning code ([benchmarks/dl_bench.cpp](benchmarks/dl_bench.cpp)) need
deep learning and `-DEML_BUILD_BENCHMARKS=ON`:

```sh
cmake -B build -DCMAKE_CXX_COMPILER=clang++ -DEML_BUILD_DL=ON -DEML_BUILD_BENCHMARKS=ON \
      -DAdaptiveCpp_DIR=<adaptivecpp>/lib/cmake/AdaptiveCpp
cmake --build build --target eml_dl_bench
./build/benchmarks/eml_dl_bench                 # every section
./build/benchmarks/eml_dl_bench matmul conv     # sections: launch matmul broadcast optim mlp conv
```

Run the binary twice: the first run compiles the kernels. A hot GPU slows down by itself
(thermal throttling), so check the GPU clocks before comparing two numbers.

## To-do

- [x] Autograd: computation graph, `backward()`, gradients for every tensor operation
- [x] Layers: `Linear`, weight initialization
- [x] Losses: MSE, cross-entropy
- [x] Optimizers: SGD, Adam
- [x] End-to-end example: train a small MLP on the GPU
- [x] Later: convolutions, dropout, batch norm, saving and loading models, dataset loading
- [x] GPU performance: `matmul` without copies and with register tiling, fast indexing of strided
      tensors (also in the convolution kernels), one parameter buffer with a fused optimizer step
- [x] Benchmarks of the deep learning code
- [ ] Less host time per operation: small networks are limited by the CPU, not by the GPU
- [ ] API documentation in Markdown files

## License

MIT, see [LICENSE.md](LICENSE.md).
