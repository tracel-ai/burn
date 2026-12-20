# Tensor

As previously explained in the [model section](../basic-workflow/model.md), `Tensor` has a const
generic for its dimensionality `D` and an optional tensor kind:

```rust, ignore
Tensor<D>           // Float tensor (default)
Tensor<D, Float>    // Explicit float tensor
Tensor<D, Int>      // Int tensor
Tensor<D, Bool>     // Bool tensor
```

### Data types

A tensor has an element type, but unlike its `Float`/`Int`/`Bool` kind that type is a runtime
property rather than a generic parameter on `Tensor`. When a tensor is created without an explicit
dtype (for example with `Tensor::zeros`, `Tensor::ones` or `from_floats`), the element type comes
from a set of **default data types** that each device keeps. You can inspect the current defaults
with [`Device::settings`](https://docs.rs/burn/latest/burn/tensor/struct.Device.html):

```rust, ignore
use burn::tensor::Device;

let device = Device::wgpu(Default::default());
let settings = device.settings();
// settings.float_dtype, settings.int_dtype, settings.bool_dtype
```

To use a different default (e.g. `f16` for floats), configure the device with
[`Device::configure`](https://docs.rs/burn/latest/burn/tensor/struct.Device.html) before creating
any tensor on it:

```rust, ignore
use burn::tensor::{Device, FloatDType, IntDType};

let mut device = Device::wgpu(Default::default());
device.configure((FloatDType::F16, IntDType::I32))?;

// Float tensors created after this default to F16
let floats = Tensor::<2>::zeros([2, 3], &device);
```

> **Default data types lock on first use.** A device's defaults can only be initialized **once**,
> and that initialization must happen _before_ the first tensor operation on the device. The first
> tensor created on an unconfigured device permanently locks the defaults to the backend's values.
> Any later call to `configure` (or `set_default_dtypes`) for that device returns a
> `DeviceError::AlreadyInitialized` error instead of silently changing (or ignoring) the width.

Because the default width is a per-device property, you cannot have two different default float
widths active on the same device within a single process. If you need values at more than one
precision, create the other tensors with an explicit dtype by passing a `(&device, dtype)` tuple as
the creation options (this tuple is just a convenient conversion into
[`TensorCreationOptions`](https://docs.rs/burn/latest/burn/tensor/struct.TensorCreationOptions.html)):

```rust, ignore
use burn::tensor::DType;

// device defaults to f32
let x = Tensor::<2>::zeros([2, 3], &device);                   // f32
let x_f64 = Tensor::<2>::zeros([2, 3], (&device, DType::F64)); // explicit f64
```

To convert an _existing_ tensor to another element type, use
[`cast`](https://docs.rs/burn/latest/burn/tensor/struct.Tensor.html#method.cast):

```rust, ignore
let x_f64 = x.cast(FloatDType::F64); // convert the f32 tensor above to f64
```

Burn Tensors are defined by the number of dimensions D in their declaration as opposed to their shape.
The actual shape of the tensor is inferred from its initialization. For example, a Tensor of size
(5,) is initialized as below:

```rust, ignore
let floats = [1.0, 2.0, 3.0, 4.0, 5.0];

// Get the default device
let device = Default::default();

// correct: Tensor is 1-Dimensional with 5 elements
let tensor_1 = Tensor::<1>::from_floats(floats, &device);

// incorrect: let tensor_1 = Tensor::<5>::from_floats(floats, &device);
// this will lead to an error and is for creating a 5-D tensor
```

### Initialization

Burn Tensors are primarily initialized using the `from_data()` method which takes the `TensorData`
struct as input. The `TensorData` fields are private: `shape()` and `dtype()` return the shape and
data type, and the values, stored as bytes, can be accessed via any of the following methods:
`as_slice`, `as_mut_slice`, `try_to_vec`, `try_to_vec_as` and `iter`. To retrieve the data from a
tensor, the method `.to_data()` should be employed when intending to reuse the tensor afterward.
Alternatively, `.into_data()` is recommended for one-time use. Let's look at a couple of examples
for initializing a tensor from different inputs.

```rust, ignore

// Initialization on the selected runtime device
let tensor_1 = Tensor::<1>::from_data([1.0, 2.0, 3.0], &device);

// Initialization from TensorData
let tensor_2 = Tensor::<1>::from_data(TensorData::from([1.0, 2.0, 3.0]), &device);

// Initialization using from_floats (Recommended for f32 ElementType)
// Will be converted to TensorData internally.
let tensor_3 = Tensor::<1>::from_floats([1.0, 2.0, 3.0], &device);

// Initialization of Int Tensor from array slices
let arr: [i32; 6] = [1, 2, 3, 4, 5, 6];
let tensor_4 = Tensor::<1, Int>::from_data(TensorData::from(&arr[0..3]), &device);

// Initialization from a custom type

struct BodyMetrics {
    age: i8,
    height: i16,
    weight: f32
}

let bmi = BodyMetrics{
        age: 25,
        height: 180,
        weight: 80.0
    };
let data  = TensorData::from([bmi.age as f32, bmi.height as f32, bmi.weight]);
let tensor_5 = Tensor::<1>::from_data(data, &device);

```

Reading a tensor's data is also where a failed computation surfaces. `into_data()` and `to_data()`
panic in that case; use `try_into_data()` or `try_to_data()` to handle the `ExecutionError` instead.

## Ownership and Cloning

Almost all Burn operations take ownership of the input tensors. Therefore, reusing a tensor multiple
times will necessitate cloning it. Let's look at an example to understand the ownership rules and
cloning better. Suppose we want to do a simple min-max normalization of an input tensor.

```rust, ignore
let input = Tensor::<1>::from_floats([1.0, 2.0, 3.0, 4.0], &device);
let min = input.min();
let max = input.max();
let input = (input - min).div(max - min);
```

With PyTorch tensors, the above code would work as expected. However, Rust's strict ownership rules
will give an error and prevent using the input tensor after the first `.min()` operation. The
ownership of the input tensor is transferred to the variable `min` and the input tensor is no longer
available for further operations. Burn Tensors like most complex primitives do not implement the
`Copy` trait and therefore have to be cloned explicitly. Now let's rewrite a working example of
doing min-max normalization with cloning.

```rust, ignore
let input = Tensor::<1>::from_floats([1.0, 2.0, 3.0, 4.0], &device);
let min = input.clone().min();
let max = input.clone().max();
let input = (input.clone() - min.clone()).div(max - min);
println!("{}", input.to_data());// Success: [0.0, 0.33333334, 0.6666667, 1.0]

// Notice that max, min have been moved in last operation so
// the below print will give an error.
// If we want to use them for further operations,
// they will need to be cloned in similar fashion.
// println!("{:?}", min.to_data());
```

We don't need to be worried about memory overhead because with cloning, the tensor's buffer isn't
copied, and only a reference to it is increased. This makes it possible to determine exactly how
many times a tensor is used, which is very convenient for reusing tensor buffers or even fusing
operations into a single kernel ([burn-fusion](https://docs.rs/burn-fusion/latest/burn_fusion/)). For
that reason, we don't provide explicit inplace operations. If a tensor is used only one time,
inplace operations will always be used when available.

## Shape Assertions

The rank of a tensor is checked by the type system, and `let [b, t, c] = x.dims();` names its axes.
To check the size of each axis, use the shape macros from the prelude:

```rust, ignore
let [batch_size, seq_length, _] = x.dims();
assert_shape!(x, [_, _, 80]);
assert_shape!(y, [batch_size, seq_length, 256]);
assert_shape!(flat, [batch_size * seq_length, 256]);
assert_shape!(w, [.., 256]); // any rank, last axis checked
debug_assert_shape!(z, [batch_size, _, 256]);
```

See [Forward Contract](./module.md#forward-contract) for the slot syntax and guidance on which macro
to use where.

## Tensor Operations

Normally with PyTorch, explicit inplace operations aren't supported during the backward pass, making
them useful only for data preprocessing or inference-only model implementations. With Burn, you can
focus more on _what_ the model should do, rather than on _how_ to do it. We take the responsibility
of making your code run as fast as possible during training as well as inference. The same
principles apply to broadcasting; all operations support broadcasting unless specified otherwise.

`Tensor::matmul` and elementwise operations such as tensor addition and multiplication take two
tensors of the same rank. For example, `matmul` broadcasts the batch dimensions of `[2, 1, M, K]`
and `[1, 4, K, N]` to give a result of shape `[2, 4, M, N]`. To multiply a single `[M, K]` matrix
by a `[B, K, N]` batch, use `matrix.unsqueeze::<3>()` to give the matrix shape `[1, M, K]`.

Here, we provide a list of all supported operations along with their PyTorch equivalents. Note that
for the sake of simplicity, we ignore type signatures. For more details, refer to the
[full documentation](https://docs.rs/burn/latest/burn/tensor/struct.Tensor.html).

### Basic Operations

Those operations are available for all tensor kinds: `Int`, `Float`, and `Bool`.

| Burn                                                 | PyTorch Equivalent                                                        |
| ---------------------------------------------------- | ------------------------------------------------------------------------- |
| `Tensor::cat(tensors, dim)`                          | `torch.cat(tensors, dim)`                                                 |
| `Tensor::empty(shape, options)`                      | `torch.empty(shape, device=device, dtype=dtype)`                          |
| `tensor.empty_like()`                                | `torch.empty_like(tensor)`                                                |
| `Tensor::from_primitive(primitive)`                  | N/A                                                                       |
| `Tensor::stack(tensors, dim)`                        | `torch.stack(tensors, dim)`                                               |
| `tensor.all()`                                       | `tensor.all()`                                                            |
| `tensor.all_dim(dim)`                                | `tensor.all(dim)`                                                         |
| `tensor.any()`                                       | `tensor.any()`                                                            |
| `tensor.any_dim(dim)`                                | `tensor.any(dim)`                                                         |
| `tensor.chunk(num_chunks, dim)`                      | `tensor.chunk(num_chunks, dim)`                                           |
| `tensor.split(split_size, dim)`                      | `tensor.split(split_size, dim)`                                           |
| `tensor.split_with_sizes(split_sizes, dim)`          | `tensor.split([split_sizes], dim)`                                        |
| `tensor.device()`                                    | `tensor.device`                                                           |
| `tensor.dtype()`                                     | `tensor.dtype`                                                            |
| `tensor.dims()`                                      | `tensor.size()`                                                           |
| `tensor.equal(other)`                                | `x == y`                                                                  |
| `tensor.equal_scalar(other)`                         | `tensor.eq(other)`                                                        |
| `tensor.expand(shape)`                               | `tensor.expand(shape)`                                                    |
| `tensor.flatten(start_dim, end_dim)`                 | `tensor.flatten(start_dim, end_dim)`                                      |
| `tensor.flip(axes)`                                  | `tensor.flip(axes)`                                                       |
| `tensor.full_like(fill_value)`                       | `torch.full_like(tensor, fill_value)`                                     |
| `tensor.gather(dim, indices)`                        | `torch.gather(tensor, dim, indices)`                                      |
| `tensor.into_data()`                                 | N/A                                                                       |
| `tensor.try_into_primitive()`                        | N/A                                                                       |
| `tensor.into_scalar()`                               | `tensor.item()`                                                           |
| `tensor.mask_fill(mask, value)`                      | `tensor.masked_fill(mask, value)`                                         |
| `tensor.mask_scatter(mask, source)`                  | `tensor.masked_scatter(mask, source)`                                     |
| `tensor.mask_select(mask)`                           | `tensor.masked_select(mask)`                                              |
| `tensor.mask_where(mask, value_tensor)`              | `torch.where(mask, value_tensor, tensor)`                                 |
| `tensor.movedim(src, dst)`                           | `tensor.movedim(src, dst)`                                                |
| `tensor.narrow(dim, start, length)`                  | `tensor.narrow(dim, start, length)`                                       |
| `tensor.not_equal(other)`                            | `x != y`                                                                  |
| `tensor.not_equal_scalar(scalar)`                    | `tensor.ne(scalar)`                                                       |
| `tensor.ones_like()`                                 | `torch.ones_like(tensor)`                                                 |
| `tensor.permute(axes)`                               | `tensor.permute(axes)`                                                    |
| `tensor.repeat_dim(dim, times)`                      | `tensor.repeat(*[times if i == dim else 1 for i in range(tensor.dim())])` |
| `tensor.repeat(sizes)`                               | `tensor.repeat(sizes)`                                                    |
| `tensor.reshape(shape)`                              | `tensor.view(shape)`                                                      |
| `tensor.roll(shifts, dims)`                          | `tensor.roll(shifts, dims)`                                               |
| `tensor.roll_dim(shift, dim)`                        | `tensor.roll([shift], [dim])`                                             |
| `tensor.scatter(dim, indices, values, update)`       | `tensor.scatter_add(dim, indices, values)`                                |
| `tensor.scatter_nd(indices, values, update)`         | N/A                                                                       |
| `tensor.gather_nd(indices)`                          | N/A                                                                       |
| `tensor.select(dim, indices)`                        | `tensor.index_select(dim, indices)`                                       |
| `tensor.select_assign(dim, indices, values, update)` | `tensor.index_add(dim, indices, values)`                                  |
| `tensor.shape()`                                     | `tensor.shape`                                                            |
| `tensor.slice(slices)`                               | `tensor[(*ranges,)]`                                                      |
| `tensor.slice_assign(slices, values)`                | `tensor[(*ranges,)] = values`                                             |
| `tensor.slice_fill(slices, value)`                   | `tensor[(*ranges,)] = value`                                              |
| `tensor.slice_dim(dim, slice)`                       | N/A                                                                       |
| `tensor.select_dim(dim, index)`                      | `torch.select(tensor, dim, index)`                                        |
| `tensor.squeeze()`                                   | `tensor.squeeze()`                                                        |
| `tensor.squeeze_dim(dim)`                            | `tensor.squeeze(dim)`                                                     |
| `tensor.squeeze_dims(dims)`                          | `tensor.squeeze(dims)` where `dims` is a tuple of ints                    |
| `tensor.swap_dims(dim1, dim2)`                       | `tensor.transpose(dim1, dim2)`                                            |
| `tensor.take(dim, indices)`                          | `numpy.take(tensor, indices, dim)`                                        |
| `tensor.to_data()`                                   | N/A                                                                       |
| `tensor.to_device(device)`                           | `tensor.to(device)`                                                       |
| `tensor.transpose()`                                 | `tensor.T`                                                                |
| `tensor.t()`                                         | `tensor.T`                                                                |
| `tensor.unsqueeze()`                                 | N/A                                                                       |
| `tensor.unsqueeze_dim(dim)`                          | `tensor.unsqueeze(dim)`                                                   |
| `tensor.unsqueeze_dims(dims)`                        | N/A                                                                       |
| `tensor.zeros_like()`                                | `torch.zeros_like(tensor)`                                                |
| `Tensor::full(shape, fill_value, options)`           | `torch.full(shape, fill_value, device=device, dtype=dtype)`               |
| `Tensor::ones(shape, options)`                       | `torch.ones(shape, device=device, dtype=dtype)`                           |
| `Tensor::zeros(shape, options)`                      | `torch.zeros(shape, device=device, dtype=dtype)`                          |

`mask_scatter` writes consecutive values from a 1D source into the true positions of the mask in
row-major order. Burn requires the mask to have the same shape as the input and exactly one source
value per true position. Like `mask_select`, it synchronizes with the device and may read the entire
mask back to the host. Use `mask_scatter_async` when the device cannot be read synchronously.

### Numeric Operations

Those operations are available for numeric tensor kinds: `Float` and `Int`.

| Burn                                                            | PyTorch Equivalent                            |
| --------------------------------------------------------------- | --------------------------------------------- |
| `tensor.abs()`                                                  | `torch.abs(tensor)`                           |
| `tensor.add(other)` or `tensor + other`                         | `tensor + other`                              |
| `tensor.add_scalar(scalar)` or `tensor + scalar`                | `tensor + scalar`                             |
| `tensor.argmax(dim)`                                            | `tensor.argmax(dim)`                          |
| `tensor.argmin(dim)`                                            | `tensor.argmin(dim)`                          |
| `tensor.argsort(dim)`                                           | `tensor.argsort(dim)`                         |
| `tensor.argsort_descending(dim)`                                | `tensor.argsort(dim, descending=True)`        |
| `tensor.argtopk(k, dim)`                                        | `tensor.topk(k, dim).indices`                 |
| `tensor.bool()`                                                 | `tensor.bool()`                               |
| `tensor.clamp(min, max)`                                        | `torch.clamp(tensor, min=min, max=max)`       |
| `tensor.clamp_max(max)`                                         | `torch.clamp(tensor, max=max)`                |
| `tensor.clamp_min(min)`                                         | `torch.clamp(tensor, min=min)`                |
| `tensor.cumsum(dim)`                                            | `tensor.cumsum(dim)`                          |
| `tensor.cumprod(dim)`                                           | `tensor.cumprod(dim)`                         |
| `tensor.cummin(dim)`                                            | `tensor.cummin(dim)`                          |
| `tensor.cummax(dim)`                                            | `tensor.cummax(dim)`                          |
| `tensor.div(other)` or `tensor / other`                         | `tensor / other`                              |
| `tensor.div_scalar(scalar)` or `tensor / scalar`                | `tensor / scalar`                             |
| `tensor.dot(other)`                                             | `torch.dot(tensor, other)`                    |
| `tensor.greater(other)`                                         | `tensor.gt(other)`                            |
| `tensor.greater_scalar(scalar)`                                 | `tensor.gt(scalar)`                           |
| `tensor.greater_equal(other)`                                   | `tensor.ge(other)`                            |
| `tensor.greater_equal_scalar(scalar)`                           | `tensor.ge(scalar)`                           |
| `tensor.lower(other)`                                           | `tensor.lt(other)`                            |
| `tensor.lower_scalar(scalar)`                                   | `tensor.lt(scalar)`                           |
| `tensor.lower_equal(other)`                                     | `tensor.le(other)`                            |
| `tensor.lower_equal_scalar(scalar)`                             | `tensor.le(scalar)`                           |
| `tensor.max()`                                                  | `tensor.max()`                                |
| `tensor.max_abs()`                                              | `tensor.abs().max()`                          |
| `tensor.max_abs_dim(dim)`                                       | `tensor.abs().max(dim, keepdim=True)`         |
| `tensor.max_abs_dims(dims)`                                     | `tensor.abs().max(dims, keepdim=True)`        |
| `tensor.max_dim(dim)`                                           | `tensor.max(dim, keepdim=True)`               |
| `tensor.max_dims(dims)`                                         | `tensor.max(dims, keepdim=True)`              |
| `tensor.max_dim_with_indices(dim)`                              | N/A                                           |
| `tensor.max_pair(other)`                                        | `torch.Tensor.max(a,b)`                       |
| `tensor.mean()`                                                 | `tensor.mean()`                               |
| `tensor.mean_dim(dim)`                                          | `tensor.mean(dim, keepdim=True)`              |
| `tensor.mean_dims(dims)`                                        | `tensor.mean(dims, keepdim=True)`             |
| `tensor.min()`                                                  | `tensor.min()`                                |
| `tensor.min_dim(dim)`                                           | `tensor.min(dim, keepdim=True)`               |
| `tensor.min_dims(dims)`                                         | `tensor.min(dims, keepdim=True)`              |
| `tensor.min_dim_with_indices(dim)`                              | N/A                                           |
| `tensor.min_pair(other)`                                        | `torch.Tensor.min(a,b)`                       |
| `tensor.mul(other)` or `tensor * other`                         | `tensor * other`                              |
| `tensor.mul_scalar(scalar)` or `tensor * scalar`                | `tensor * scalar`                             |
| `tensor.neg()` or `-tensor`                                     | `-tensor`                                     |
| `tensor.one_hot(num_classes)`                                   | `torch.nn.functional.one_hot`                 |
| `tensor.one_hot_fill(num_classes, on_value, off_value, axis)`   | N/A                                           |
| `tensor.pad(pads, mode)`                                        | `torch.nn.functional.pad(tensor, pads, mode)` |
| `tensor.powf(other)` or `tensor.powi(intother)`                 | `tensor.pow(other)`                           |
| `tensor.powf_scalar(scalar)` or `tensor.powi_scalar(intscalar)` | `tensor.pow(scalar)`                          |
| `tensor.prod()`                                                 | `tensor.prod()`                               |
| `tensor.prod_dim(dim)`                                          | `tensor.prod(dim, keepdim=True)`              |
| `tensor.prod_dims(dims)`                                        | `tensor.prod(dims, keepdim=True)`             |
| `tensor.rem(other)` or `tensor % other`                         | `tensor % other`                              |
| `tensor.sign()`                                                 | `tensor.sign()`                               |
| `tensor.sort(dim)`                                              | `tensor.sort(dim).values`                     |
| `tensor.sort_descending(dim)`                                   | `tensor.sort(dim, descending=True).values`    |
| `tensor.sort_descending_with_indices(dim)`                      | `tensor.sort(dim, descending=True)`           |
| `tensor.sort_with_indices(dim)`                                 | `tensor.sort(dim)`                            |
| `tensor.sub(other)` or `tensor - other`                         | `tensor - other`                              |
| `tensor.sub_scalar(scalar)` or `tensor - scalar`                | `tensor - scalar`                             |
| `tensor.sum()`                                                  | `tensor.sum()`                                |
| `tensor.sum_dim(dim)`                                           | `tensor.sum(dim, keepdim=True)`               |
| `tensor.sum_dims(dims)`                                         | `tensor.sum(dims, keepdim=True)`              |
| `tensor.sum_dims_squeeze(dims)`                                 | `tensor.sum(dims, keepdim=False)`             |
| `tensor.topk(k, dim)`                                           | `tensor.topk(k, dim).values`                  |
| `tensor.topk_with_indices(k, dim)`                              | `tensor.topk(k, dim)`                         |
| `tensor.tril(diagonal)`                                         | `torch.tril(tensor, diagonal)`                |
| `tensor.triu(diagonal)`                                         | `torch.triu(tensor, diagonal)`                |
| `tensor.unfold(dim, size, step)`                                | `tensor.unfold(dim, size, step)`              |
| `Tensor::eye(size, device)`                                     | `torch.eye(size, device=device)`              |
| `scalar - tensor`                                               | `scalar - tensor`                             |

### Float Operations

Those operations are only available for `Float` tensors.

| Burn API                                     | PyTorch Equivalent                         |
| -------------------------------------------- | ------------------------------------------ |
| `tensor.acos()`                              | `tensor.acos()`                            |
| `tensor.acosh()`                             | `tensor.acosh()`                           |
| `tensor.all_close(other, Some(rtol), Some(atol))` | `torch.allclose(tensor, other, rtol=rtol, atol=atol)` |
| `tensor.asin()`                              | `tensor.asin()`                            |
| `tensor.asinh()`                             | `tensor.asinh()`                           |
| `tensor.atan()`                              | `tensor.atan()`                            |
| `tensor.atanh()`                             | `tensor.atanh()`                           |
| `tensor.atan2(other_tensor)`                 | `tensor.atan2(other_tensor)`               |
| `tensor.cast(dtype)`                         | `tensor.to(dtype)`                         |
| `tensor.ceil()`                              | `tensor.ceil()`                            |
| `tensor.contains_nan()`                      | N/A                                        |
| `tensor.cos()`                               | `tensor.cos()`                             |
| `tensor.cosh()`                              | `tensor.cosh()`                            |
| `tensor.cross(other)`                        | `torch.cross(tensor, other)`               |
| `tensor.deg2rad()`                           | `torch.deg2rad()`                          |
| `tensor.erf()`                               | `tensor.erf()`                             |
| `tensor.exp()`                               | `tensor.exp()`                             |
| `tensor.floor()`                             | `tensor.floor()`                           |
| `tensor.fmod(other)`                         | `tensor.fmod(other)`                       |
| `tensor.fmod_scalar(scalar)`                 | `tensor.fmod(scalar)`                      |
| `tensor.from_floats(floats, device)`         | N/A                                        |
| `tensor.int()`                               | Similar to `tensor.to(torch.long)`         |
| `tensor.is_close(other, Some(rtol), Some(atol))` | `torch.isclose(tensor, other, rtol=rtol, atol=atol)` |
| `tensor.is_finite()`                         | `torch.isfinite(tensor)`                   |
| `tensor.is_inf()`                            | `torch.isinf(tensor)`                      |
| `tensor.is_nan()`                            | `torch.isnan(tensor)`                      |
| `tensor.log()`                               | `tensor.log()`                             |
| `tensor.log1p()`                             | `tensor.log1p()`                           |
| `tensor.matmul(other)`                       | `tensor.matmul(other)`                     |
| `tensor.nan_max()`                           | N/A                                        |
| `tensor.nan_max_dim(dim)`                    | N/A                                        |
| `tensor.nan_min()`                           | N/A                                        |
| `tensor.nan_min_dim(dim)`                    | N/A                                        |
| `tensor.rad2deg()`                           | `torch.rad2deg()`                          |
| `tensor.random(shape, distribution, device)` | N/A                                        |
| `tensor.random_like(distribution)`           | `torch.rand_like()` only uniform           |
| `tensor.recip()` or `1.0 / tensor`           | `tensor.reciprocal()` or `1.0 / tensor`    |
| `tensor.round()`                             | `tensor.round()`                           |
| `tensor.round_to(decimals)`                  | `torch.round(tensor, decimals=decimals)`   |
| `tensor.sin()`                               | `tensor.sin()`                             |
| `tensor.sinh()`                              | `tensor.sinh()`                            |
| `tensor.square()`                            | `tensor.square()`                          |
| `tensor.sqrt()`                              | `tensor.sqrt()`                            |
| `tensor.tan()`                               | `tensor.tan()`                             |
| `tensor.tanh()`                              | `tensor.tanh()`                            |
| `tensor.trunc()`                             | `tensor.trunc()`                           |
| `tensor.var(dim)`                            | `tensor.var(dim)`                          |
| `tensor.var_bias(dim)`                       | N/A                                        |
| `tensor.var_mean(dim)`                       | N/A                                        |
| `tensor.var_mean_bias(dim)`                  | N/A                                        |
| `tensor.median(dim)`                         | `tensor.median(dim)`                       |
| `tensor.median_with_indices(dim)`            | `tensor.median(dim)`                       |

### Int Operations

Those operations are only available for `Int` tensors.

| Burn API                                    | PyTorch Equivalent                                      |
| ------------------------------------------- | ------------------------------------------------------- |
| `Tensor::arange(5..10, device)`             | `tensor.arange(start=5, end=10, device=device)`         |
| `Tensor::arange_step(5..10, 2, device)`     | `tensor.arange(start=5, end=10, step=2, device=device)` |
| `tensor.bitwise_and(other)`                 | `torch.bitwise_and(tensor, other)`                      |
| `tensor.bitwise_and_scalar(scalar)`         | `torch.bitwise_and(tensor, scalar)`                     |
| `tensor.bitwise_not()`                      | `torch.bitwise_not(tensor)`                             |
| `tensor.bitwise_left_shift(other)`          | `torch.bitwise_left_shift(tensor, other)`               |
| `tensor.bitwise_left_shift_scalar(scalar)`  | `torch.bitwise_left_shift(tensor, scalar)`              |
| `tensor.bitwise_right_shift(other)`         | `torch.bitwise_right_shift(tensor, other)`              |
| `tensor.bitwise_right_shift_scalar(scalar)` | `torch.bitwise_right_shift(tensor, scalar)`             |
| `tensor.bitwise_or(other)`                  | `torch.bitwise_or(tensor, other)`                       |
| `tensor.bitwise_or_scalar(scalar)`          | `torch.bitwise_or(tensor, scalar)`                      |
| `tensor.bitwise_xor(other)`                 | `torch.bitwise_xor(tensor, other)`                      |
| `tensor.bitwise_xor_scalar(scalar)`         | `torch.bitwise_xor(tensor, scalar)`                     |
| `tensor.float()`                            | `tensor.to(torch.float)`                                |
| `tensor.from_ints(ints)`                    | N/A                                                     |
| `tensor.cartesian_grid(shape, device)`      | N/A                                                     |

### Bool Operations

Those operations are only available for `Bool` tensors.

| Burn API                             | PyTorch Equivalent              |
| ------------------------------------ | ------------------------------- |
| `Tensor::diag_mask(shape, diagonal)` | N/A                             |
| `Tensor::tril_mask(shape, diagonal)` | N/A                             |
| `Tensor::triu_mask(shape, diagonal)` | N/A                             |
| `tensor.argwhere()`                  | `tensor.argwhere()`             |
| `tensor.bool_and()`                  | `tensor.logical_and()`          |
| `tensor.bool_not()`                  | `tensor.logical_not()`          |
| `tensor.bool_or()`                   | `tensor.logical_or()`           |
| `tensor.bool_xor()`                  | `tensor.logical_xor()`          |
| `tensor.float()`                     | `tensor.to(torch.float)`        |
| `tensor.int()`                       | `tensor.to(torch.long)`         |
| `tensor.nonzero()`                   | `tensor.nonzero(as_tuple=True)` |

### Quantization Operations

Those operations are only available for `Float` tensors on backends that implement quantization
strategies.

| Burn API                           | PyTorch Equivalent |
| ---------------------------------- | ------------------ |
| `tensor.quantize(scheme, qparams)` | N/A                |
| `tensor.dequantize()`              | N/A                |

## Einstein Summation

Use `einsum!` to express tensor contractions with an equation. Each letter names an input axis;
commas separate operands, and `->` lists the output axes in order. Values are multiplied along
matching labels and summed over labels omitted from the output. For example, `"ij,jk->ik"`
multiplies two matrices and sums over `j`.

| Equation               | Operation                                             |
| ---------------------- | ----------------------------------------------------- |
| `"ij,jk->ik"`          | Matrix multiplication                                 |
| `"ij->ji"`             | Transpose                                             |
| `"ii->i"`              | Extract a diagonal                                    |
| `"ii->"`               | Trace (sum of the diagonal)                           |
| `"i,i->"`              | Dot product                                           |
| `"...ij,...jk->...ik"` | Matrix multiplication with broadcast batch dimensions |

```rust,ignore
use burn::tensor::{Tensor, einsum};

// Queries: [batch, queries, channels]; features: [batch, channels, height, width].
// Sum over channels to produce [batch, queries, height, width].
let masks = einsum!("bqc,bchw->bqhw", &queries, &features);

// Runtime equations accept operands of different ranks through `.into()`.
let equation = "ij,j->i";
let output = Tensor::<1>::einsum(equation, [matrix.into(), vector.into()]);
```

The macro checks the equation, operand count, and statically determined ranks at compile time.
Shapes and broadcasting are checked at runtime.

### Broadcasting and diagonals

Matching labels across operands must have equal sizes or a size of one, which broadcasts to the
other size. Repeated labels within a single operand extract a diagonal and require equal axis sizes;
singleton broadcasting does not apply there.

An ellipsis (`...`) matches zero or more axes. Ellipsis dimensions broadcast from the right:
`"...ij,...jk->...ik"` can multiply shapes `[2, 3, 4]` and `[4, 5]` to produce `[2, 3, 5]`. Supply
the result type when an output ellipsis has unknown width:

```rust,ignore
let result: Tensor<3> = einsum!("...ij,...jk->...ik", batches, matrix);
```

Omitting `...` from an explicit output sums over its dimensions. With no `->`, the output contains
the ellipsis first, followed by labels occurring exactly once across all inputs, sorted `A-Z`, then
`a-z`. Each axis label is a single letter from `a-z` or `A-Z`. Uppercase and lowercase letters are
distinct labels.

### Types and limitations

Float and Int operands must share their kind, dtype, and device. Scalar results have shape `[1]`; an
empty input subscript also accepts a tensor of shape `[1]`. Quantized operands are unsupported.
Operands are contracted from left to right using existing tensor operations, so floating-point
contractions support autodiff. The implementation does not search for an optimized contraction
order.

Run the matrix multiplication, mask prediction, and gradient demo from the repository:

```sh
cargo run -p burn-tensor --example einsum --features flex,autodiff
```

## Activation Functions

| Burn API                                          | PyTorch Equivalent                                  |
| ------------------------------------------------- | --------------------------------------------------- |
| `activation::celu(tensor, alpha)`                 | `nn.functional.celu(tensor, alpha)`                 |
| `activation::elu(tensor, alpha)`                  | `nn.functional.elu(tensor, alpha)`                  |
| `activation::gelu(tensor)`                        | `nn.functional.gelu(tensor)`                        |
| `activation::glu(tensor, dim)`                    | `nn.functional.glu(tensor, dim)`                    |
| `activation::hard_shrink(tensor, lambda)`         | `nn.functional.hardshrink(tensor, lambd)`           |
| `activation::hard_sigmoid(tensor, alpha, beta)`   | `nn.functional.hardsigmoid(tensor)`                 |
| `activation::hard_swish(tensor)`                  | `nn.functional.hardswish(tensor)`                   |
| `activation::hardtanh(tensor, min_val, max_val)`  | `nn.functional.hardtanh(tensor, min_val, max_val)`  |
| `activation::leaky_relu(tensor, negative_slope)`  | `nn.functional.leaky_relu(tensor, negative_slope)`  |
| `activation::log_sigmoid(tensor)`                 | `nn.functional.log_sigmoid(tensor)`                 |
| `activation::log_softmax(tensor, dim)`            | `nn.functional.log_softmax(tensor, dim)`            |
| `activation::mish(tensor)`                        | `nn.functional.mish(tensor)`                        |
| `activation::prelu(tensor,alpha)`                 | `nn.functional.prelu(tensor,weight)`                |
| `activation::quiet_softmax(tensor, dim)`          | `nn.functional.quiet_softmax(tensor, dim)`          |
| `activation::relu(tensor)`                        | `nn.functional.relu(tensor)`                        |
| `activation::relu6(tensor)`                       | `nn.functional.relu6(tensor)`                       |
| `activation::shrink(tensor, lambda, bias)`        | _No direct equivalent_                              |
| `activation::soft_shrink(tensor, lambda)`         | `nn.functional.softshrink(tensor, lambd)`           |
| `activation::sigmoid(tensor)`                     | `nn.functional.sigmoid(tensor)`                     |
| `activation::selu(tensor)`                        | `nn.functional.selu(tensor)`                        |
| `activation::silu(tensor)`                        | `nn.functional.silu(tensor)`                        |
| `activation::softmax(tensor, dim)`                | `nn.functional.softmax(tensor, dim)`                |
| `activation::softmin(tensor, dim)`                | `nn.functional.softmin(tensor, dim)`                |
| `activation::softplus(tensor, beta)`              | `nn.functional.softplus(tensor, beta)`              |
| `activation::softsign(tensor)`                    | `nn.functional.softsign(tensor)`                    |
| `activation::tanh(tensor)`                        | `nn.functional.tanh(tensor)`                        |
| `activation::tanhshrink(tensor)`                  | `nn.functional.tanhshrink(tensor)`                  |
| `activation::threshold(tensor, threshold, value)` | `nn.functional.threshold(tensor, threshold, value)` |
| `activation::thresholded_relu(tensor, alpha)`     | `nn.functional.threshold(tensor, alpha, 0)`         |

## Grid Functions

| Burn API                                            | PyTorch Equivalent                                             |
| --------------------------------------------------- | -------------------------------------------------------------- |
| `grid::affine_grid_2d(transformation_tensor, dims)` | `nn.functional.affine_grid(theta_tensor, size, align_corners)` |
| `grid::meshgrid(tensors, GridIndexing::Matrix)`     | `torch.meshgrid(tensors, indexing="ij")`                       |
| `grid::meshgrid(tensors, GridIndexing::Cartesian)`  | `torch.meshgrid(tensors, indexing="xy")`                       |
| `grid::meshgrid_stack(tensors, index_pos)`          | _No direct equivalent_                                         |

## Linalg Functions

| Burn API                                           | PyTorch Equivalent                                  |
| -------------------------------------------------- | --------------------------------------------------- |
| `linalg::cosine_similarity(x1, x2, dim, eps)`      | `nn.functional.cosine_similarity(x1, x2, dim, eps)` |
| `linalg::det(tensor)`                              | `torch.linalg.det(tensor)`                          |
| `linalg::diag(tensor)`                             | `torch.diag(tensor)`                                |
| `linalg::l0_norm(tensor, dim)`                     | _No direct equivalent_                              |
| `linalg::l1_norm(tensor, dim)`                     | _No direct equivalent_                              |
| `linalg::l2_norm(tensor, dim)`                     | _No direct equivalent_                              |
| `linalg::lp_norm(tensor, p, dim)`                  | _No direct equivalent_                              |
| `linalg::lu(tensor)`                               | `torch.linalg.lu(tensor)`                           |
| `linalg::qr(tensor)`                               | `torch.linalg.qr(tensor)`                           |
| `linalg::solve(a, b)`                              | `torch.linalg.solve(a, b)`                          |
| `linalg::svd(tensor, sweeps)`                      | `torch.linalg.svd(tensor)`                          |
| `linalg::matvec(matrix, vector)`                   | `torch.matmul(matrix, vector)` / `@` operator       |
| `linalg::max_abs_norm(tensor, dim)`                | _No direct equivalent_                              |
| `linalg::min_abs_norm(tensor, dim)`                | _No direct equivalent_                              |
| `linalg::outer(lhs, rhs)`                          | `torch.outer(lhs, rhs)` / `einsum("bi,bj->bij", …)` |
| `linalg::outer_dim(lhs, rhs, dim)`                 | _No direct equivalent_                              |
| `linalg::trace(tensor)`                            | `torch.trace(tensor)`                               |
| `linalg::vector_norm(tensor, p, dim)`              | `torch.linalg.vector_norm(tensor, p, dim)`          |
| `linalg::vector_normalize(tensor, norm, dim, eps)` | `nn.functional.normalize(tensor, p, dim, eps)`      |

## Signal Processing Functions

Signal-processing helpers live in the `burn-signal` extension crate and operate on real-valued
float tensors. Enable Burn's optional `signal` feature to use `burn::signal`; the compatibility
path `burn::tensor::signal` exports the same functions. The direct `burn_tensor::signal` and
`burn_core::tensor::signal` paths have been removed.

FFT operations use the `SignalOps` backend extension. Windows and STFT/ISTFT
compose tensor operations. Enable `autodiff` to differentiate through FFTs. Remote servers and
captured-graph interpreters must register `burn_signal::register_fft_ops` in their custom-operation
registry (with the `router` feature enabled).

FFT length `n` (and `n_fft` in STFT) can be any size: when `n` is `Some(size)`, the input is
truncated or zero-padded to `size` and the output has `size / 2 + 1` frequency bins. Power-of-two
sizes use the backend's radix-2 FFT, while other sizes fall back to Bluestein's chirp-z algorithm.

| Burn API                                              | PyTorch Equivalent                                                                |
| ----------------------------------------------------- | --------------------------------------------------------------------------------- |
| `signal::rfft(tensor, dim, n)`                        | `torch.fft.rfft(tensor, n, dim)`                                                  |
| `signal::irfft(re, im, dim, n)`                       | `torch.fft.irfft(complex, n, dim)`                                                |
| `signal::cfft(re, im, dim, n)`                        | `torch.fft.fft(complex, n, dim)`                                                 |
| `signal::ifft(re, im, dim, n)`                        | `torch.fft.ifft(complex, n, dim)`                                                |
| `signal::stft(signal, window, options)`               | `torch.stft(signal, n_fft, hop_length, win_length, window, center)`               |
| `signal::istft(stft_matrix, window, length, options)` | `torch.istft(stft_matrix, n_fft, hop_length, win_length, window, center, length)` |
| `signal::blackman_window(size, periodic, options)`    | `torch.blackman_window(size, periodic)`                                           |
| `signal::hamming_window(size, periodic, options)`     | `torch.hamming_window(size, periodic)`                                            |
| `signal::hann_window(size, periodic, options)`        | `torch.hann_window(size, periodic)`                                               |

`stft` and `istft` share a `StftOptions` struct with fields `n_fft`, `hop_length`, `win_length`,
`center`, and `onesided`. Use `StftOptions::new(n_fft)` for PyTorch-style defaults
(`hop_length = n_fft / 4`, `win_length = None`, `center = true`, `onesided = true`). The option set
is validated on entry to both `stft` and `istft`; `n_fft` can be any size and
`hop_length <= effective_win_length` (the COLA prerequisite for invertibility).

## Displaying Tensor Details

Burn provides flexible options for displaying tensor information, allowing you to control the level
of detail and formatting to suit your needs.

### Basic Display

To display a detailed view of a tensor, you can simply use Rust's `println!` or `format!` macros:

```rust, ignore
let tensor = Tensor::<2>::full([2, 3], 0.123456789, &Default::default());
println!("{}", tensor);
```

This will output:

```
Tensor {
  data:
[[0.12345679, 0.12345679, 0.12345679],
 [0.12345679, 0.12345679, 0.12345679]],
  shape:  [2, 3],
  device:  Cpu,
  backend:  "flex",
  kind:  "Float",
  dtype:  "f32",
}
```

### Controlling Precision

You can control the number of decimal places displayed using Rust's formatting syntax:

```rust
println!("{:.2}", tensor);
```

Output:

```
Tensor {
  data:
[[0.12, 0.12, 0.12],
 [0.12, 0.12, 0.12]],
  shape:  [2, 3],
  device:  Cpu,
  backend:  "flex",
  kind:  "Float",
  dtype:  "f32",
}
```

### Global Print Options

For more fine-grained control over tensor printing, Burn provides a `PrintOptions` struct and a
`set_print_options` function:

```rust, ignore
use burn::tensor::{set_print_options, PrintOptions};

let print_options = PrintOptions {
    precision: Some(2),
    ..Default::default()
};

set_print_options(print_options);
```

Options:

- `precision`: Number of decimal places for floating-point numbers (default: None)
- `threshold`: Maximum number of elements to display before summarizing (default: 1000)
- `edge_items`: Number of items to show at the beginning and end of each dimension when summarizing
  (default: 3)

  ### Checking Tensor Closeness

  Burn provides a utility function `check_closeness` to compare two tensors and assess their
  similarity. This function is particularly useful for debugging and validating tensor operations,
  especially when working with floating-point arithmetic where small numerical differences can
  accumulate. It's also valuable when comparing model outputs during the process of importing models
  from other frameworks, helping to ensure that the imported model produces results consistent with
  the original.

  Here's an example of how to use `check_closeness`:

  ```rust, ignore
  use burn::tensor::{check_closeness, Device, Tensor};

  let device = Device::flex();
  let tensor1 = Tensor::<1>::from_floats(
      [1.0, 2.0, 3.0, 4.0, 5.0, 6.001, 7.002, 8.003, 9.004, 10.1],
      &device,
  );
  let tensor2 = Tensor::<1>::from_floats(
      [1.0, 2.0, 3.0, 4.000, 5.0, 6.0, 7.001, 8.002, 9.003, 10.004],
      &device,
  );

  check_closeness(&tensor1, &tensor2);
  ```

  The `check_closeness` function compares the two input tensors element-wise, checking their
  absolute differences against a range of epsilon values. It then prints a detailed report showing
  the percentage of elements that are within each tolerance level.

  The output provides a breakdown for different epsilon values, allowing you to assess the closeness
  of the tensors at various precision levels. This is particularly helpful when dealing with
  operations that may introduce small numerical discrepancies.

  The function uses color-coded output to highlight the results:
  - Green [PASS]: All elements are within the specified tolerance.
  - Yellow [WARN]: Most elements (90% or more) are within tolerance.
  - Red [FAIL]: Significant differences are detected.

  This utility can be invaluable when implementing or debugging tensor operations, especially those
  involving complex mathematical computations or when porting algorithms from other frameworks. It's
  also an essential tool when verifying the accuracy of imported models, ensuring that the Burn
  implementation produces results that closely match those of the original model.
