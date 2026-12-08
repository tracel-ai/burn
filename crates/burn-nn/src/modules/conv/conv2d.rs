use crate::Initializer;
use alloc::format;

use crate::modules::bounds::{self, Windowing, Windows};
use burn::instrument::{Bounds, compute};
use burn::tensor::module::conv_output_size;
use burn_core as burn;

use crate::PaddingConfig2d;
use burn::config::Config;
use burn::module::{Content, DisplaySettings, Module, ModuleDisplay, Param};
use burn::tensor::Device;
use burn::tensor::Tensor;
use burn::tensor::module::conv2d;
use burn::tensor::ops::ConvOptions;

use crate::conv::checks;

/// Configuration to create a [2D convolution](Conv2d) layer, using the [init function](Conv2dConfig::init).
#[derive(Config, Debug)]
pub struct Conv2dConfig {
    /// The number of channels.
    pub channels: [usize; 2],
    /// The size of the kernel.
    pub kernel_size: [usize; 2],
    /// The stride of the convolution.
    #[config(default = "[1, 1]")]
    pub stride: [usize; 2],
    /// Spacing between kernel elements.
    #[config(default = "[1, 1]")]
    pub dilation: [usize; 2],
    /// Controls the connections between input and output channels.
    #[config(default = "1")]
    pub groups: usize,
    /// The padding configuration.
    ///
    /// Supports symmetric and asymmetric padding. `Same` padding with even kernel sizes
    /// will automatically use asymmetric padding to preserve input dimensions.
    #[config(default = "PaddingConfig2d::Valid")]
    pub padding: PaddingConfig2d,
    /// If bias should be added to the output.
    #[config(default = true)]
    pub bias: bool,
    /// The type of function used to initialize neural network parameters
    #[config(
        default = "Initializer::KaimingUniform{gain:1.0/num_traits::Float::sqrt(3.0),fan_out_only:false}"
    )]
    pub initializer: Initializer,
}

/// Applies a 2D convolution over input tensors.
///
/// Should be created with [Conv2dConfig].
#[derive(Module, Debug)]
#[module(custom_display)]
pub struct Conv2d {
    /// Tensor of shape `[channels_out, channels_in / groups, kernel_size_1, kernel_size_2]`
    pub weight: Param<Tensor<4>>,
    /// Tensor of shape `[channels_out]`
    pub bias: Option<Param<Tensor<1>>>,
    /// Stride of the convolution.
    pub stride: [usize; 2],
    /// Size of the kernel.
    pub kernel_size: [usize; 2],
    /// Spacing between kernel elements.
    pub dilation: [usize; 2],
    /// Controls the connections between input and output channels.
    pub groups: usize,
    /// The padding configuration.
    #[module(skip)]
    pub padding: PaddingConfig2d,
}

impl Conv2dConfig {
    /// Initialize a new [conv2d](Conv2d) module.
    pub fn init(&self, device: &Device) -> Conv2d {
        checks::checks_channels_div_groups(self.channels[0], self.channels[1], self.groups);

        let shape = [
            self.channels[1],
            self.channels[0] / self.groups,
            self.kernel_size[0],
            self.kernel_size[1],
        ];

        let k = self.kernel_size.iter().product::<usize>();
        let fan_in = self.channels[0] / self.groups * k;
        let fan_out = self.channels[1] / self.groups * k;

        let weight = self
            .initializer
            .init_with(shape, Some(fan_in), Some(fan_out), device);
        let mut bias = None;

        if self.bias {
            bias = Some(self.initializer.init_with(
                [self.channels[1]],
                Some(fan_in),
                Some(fan_out),
                device,
            ));
        }

        Conv2d {
            weight,
            bias,
            stride: self.stride,
            kernel_size: self.kernel_size,
            dilation: self.dilation,
            padding: self.padding.clone(),
            groups: self.groups,
        }
    }
}

impl ModuleDisplay for Conv2d {
    fn custom_settings(&self) -> Option<DisplaySettings> {
        DisplaySettings::new()
            .with_new_line_after_attribute(false)
            .optional()
    }

    fn custom_content(&self, content: Content) -> Option<Content> {
        // Format the stride, kernel_size and dilation as strings, formatted as arrays instead of indexed.
        let stride = format!("{:?}", self.stride);
        let kernel_size = format!("{:?}", self.kernel_size);
        let dilation = format!("{:?}", self.dilation);
        let [channels_out, group_channels_in, _, _] = self.weight.dims();
        let channels_in = group_channels_in * self.groups;
        let ch_out = format!("{:?}", channels_out);
        let ch_in = format!("{:?}", channels_in);
        content
            .add("ch_in", &ch_in)
            .add("ch_out", &ch_out)
            .add("stride", &stride)
            .add("kernel_size", &kernel_size)
            .add("dilation", &dilation)
            .add("groups", &self.groups)
            .add_debug_attribute("padding", &self.padding)
            .optional()
    }
}

impl Conv2d {
    /// The options the convolution runs with, its padding resolved against `input`'s size.
    fn options(&self, input: &Tensor<4>) -> ConvOptions<2> {
        let [_batch_size, _channels_in, height_in, width_in] = input.dims();
        let effective_kernel =
            core::array::from_fn(|i| (self.kernel_size[i] - 1) * self.dilation[i] + 1);

        // Calculate padding as pairs - handles Same, Valid, and Explicit uniformly
        let ((top, bottom), (left, right)) = self.padding.calculate_padding_2d_pairs(
            height_in,
            width_in,
            &effective_kernel,
            &self.stride,
        );

        ConvOptions::new_with_padding(
            self.stride,
            [(top, bottom), (left, right)],
            self.dilation,
            self.groups,
        )
    }

    /// How the kernel's windows slide over `input`, or None where the convolution cannot size its
    /// output, which it rejects.
    fn windowing(&self, input: &Tensor<4>) -> Option<Windowing<2>> {
        let options = self.options(input);
        let output_size = conv_output_size(bounds::spatial(input), &self.weight.shape(), &options)?;
        Some(Windows::convolution(self.kernel_size, &options).over(input, output_size))
    }

    fn bounds(&self, input: &Tensor<4>) -> Option<Bounds> {
        Some(
            self.windowing(input)?
                .convolution(input, &self.weight.val(), &self.bias),
        )
    }

    /// The weight's gradient reads the input at the positions the windows read.
    fn backward_bounds(&self, input: &Tensor<4>) -> Option<Bounds> {
        let windowing = self.windowing(input)?;
        let weight = self.weight.val();
        let forward = windowing.convolution(input, &weight, &self.bias);
        Some(bounds::product_backward(
            forward,
            input,
            windowing.read(input),
            &weight,
            &self.bias,
        ))
    }

    /// Applies the forward pass on the input tensor.
    ///
    /// See [conv2d](burn::tensor::module::conv2d) for more information.
    ///
    /// # Shapes
    /// - `input`: `[batch_size, channels_in, height_in, width_in]`
    /// - `output`: `[batch_size, channels_out, height_out, width_out]`
    ///
    /// # Example
    /// ```rust,ignore
    /// use burn::nn::conv::Conv2dConfig;
    /// use burn::tensor::Tensor;
    ///
    /// let device = Default::default();
    /// let conv = Conv2dConfig::new([3, 8], [3, 3]).init(&device);
    ///
    /// let x = Tensor::<4>::zeros([1, 3, 28, 28], &device);
    /// let y = conv.forward(x);
    ///
    /// println!("{:?}", y.dims()); // [1, 8, 26, 26]
    /// ```
    #[compute(bounds = Self::bounds, backward = Self::backward_bounds)]
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let options = self.options(&input);
        conv2d(
            input,
            self.weight.val(),
            self.bias.as_ref().map(|bias| bias.val()),
            options,
        )
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{ElementConversion, Tolerance};

    use super::*;
    use burn::tensor::TensorData;
    type FT = f32;

    /// A kernel narrower than its stride steps over input positions, which its floor does not
    /// read.
    #[cfg(feature = "std")]
    #[test]
    fn a_strided_convolution_reads_the_positions_its_windows_cover() {
        let device = Default::default();
        let conv = Conv2dConfig::new([1, 1], [1, 1])
            .with_stride([2, 2])
            .with_bias(false)
            .init(&device);
        let input = Tensor::<4>::zeros([1, 1, 4, 4], &device);

        let recorded = crate::recording::recorded(|| {
            conv.forward(input);
        });

        // A 2x2 output, each window one position of the 4x4 input.
        assert_eq!(
            recorded.declared("conv2d").map(|bounds| bounds.read),
            Some((2 * 2 + 1) * 4)
        );
    }

    /// The weight's gradient reads the 2x2 positions of the 4x4 input the windows cover, and the
    /// input's gradient is written whole.
    #[cfg(feature = "std")]
    #[test]
    fn a_strided_convolution_backward_reads_the_positions_its_windows_cover() {
        let device = Device::default().autodiff();
        let conv = Conv2dConfig::new([1, 1], [1, 1])
            .with_stride([2, 2])
            .with_bias(false)
            .init(&device);
        let input = Tensor::<4>::zeros([1, 1, 4, 4], &device).require_grad();

        let recorded = crate::recording::recorded(|| {
            drop(conv.forward(input).sum().backward());
        });

        // The output's gradient and the positions read, 2x2 each, and the 1x1 weight.
        assert_eq!(
            recorded.declared_again("conv2d"),
            Some(Bounds {
                read: (4 + 1 + 4) * 4,
                write: (16 + 1) * 4,
                flops: 2 * 2 * 4,
            })
        );
    }

    /// A grouped convolution multiply-adds each output with one group's kernel, and writes the
    /// output its stride sizes.
    #[cfg(feature = "std")]
    #[test]
    fn a_grouped_convolution_declares_its_floor() {
        let device = Default::default();
        let conv = Conv2dConfig::new([4, 6], [3, 2])
            .with_stride([2, 1])
            .with_groups(2)
            .init(&device);
        let input = Tensor::<4>::zeros([2, 4, 7, 5], &device);
        let mut output = None;

        let recorded = crate::recording::recorded(|| {
            output = Some(conv.forward(input));
        });

        // The weight is `[6, 4 / 2, 3, 2]` and the output `[2, 6, 3, 4]`.
        let outputs = 2 * 6 * 3 * 4;
        assert_eq!(recorded.lines(), ["conv2d"]);
        assert_eq!(
            recorded.declared("conv2d"),
            Some(Bounds {
                read: (2 * 4 * 7 * 5 + 6 * 2 * 3 * 2 + 6) * 4,
                write: burn::instrument::tensor_bytes(&output.unwrap()),
                flops: 2 * outputs * 2 * 3 * 2,
            })
        );
    }

    #[test]
    fn initializer_default() {
        let device = Device::default();
        device.seed(0);

        let config = Conv2dConfig::new([5, 1], [5, 5]);
        let k = (config.channels[0] * config.kernel_size[0] * config.kernel_size[1]) as f64;
        let k = (config.groups as f64 / k).sqrt().elem::<FT>();
        let conv = config.init(&device);

        conv.weight.to_data().assert_within_range(-k..k);
    }

    #[test]
    fn initializer_zeros() {
        let device = Device::default();
        device.seed(0);

        let config = Conv2dConfig::new([5, 2], [5, 5]).with_initializer(Initializer::Zeros);
        let conv = config.init(&device);

        assert_eq!(config.initializer, Initializer::Zeros);
        conv.weight.to_data().assert_approx_eq::<FT>(
            &TensorData::zeros::<FT, _>(conv.weight.shape()),
            Tolerance::default(),
        );
    }

    #[test]
    fn initializer_fan_out() {
        let device = Device::default();
        device.seed(0);

        let init = Initializer::KaimingUniform {
            gain: 1.0 / 3.0f64.sqrt(),
            fan_out_only: true, // test that fan_out is passed to `init_with()`
        };

        let config = Conv2dConfig::new([5, 1], [5, 5]).with_initializer(init.clone());
        let c = config.init(&device);
        let _ = c.weight.val(); // initializes param

        assert_eq!(config.initializer, init);
    }

    #[test]
    fn initializer_fan_with_groups_is_valid() {
        let device = Device::default();
        device.seed(0);

        let init = Initializer::KaimingUniform {
            gain: 1.0 / 3.0f64.sqrt(),
            fan_out_only: true,
        };

        let config = Conv2dConfig::new([4, 4], [1, 1])
            .with_initializer(init.clone())
            .with_groups(4);
        let _ = config.init(&device);

        assert_eq!(config.initializer, init);
    }

    #[test]
    #[should_panic = "Both channels must be divisible by the number of groups."]
    fn channels_with_groups_is_invalid() {
        let device = Default::default();
        let config = Conv2dConfig::new([1, 4], [1, 1]).with_groups(4);
        let _ = config.init(&device);
    }

    #[test]
    fn same_with_even_kernel_uses_asymmetric_padding() {
        let device = Default::default();
        let config = Conv2dConfig::new([4, 4], [2, 2])
            .with_padding(PaddingConfig2d::Same)
            .with_initializer(Initializer::Constant { value: 1.0 })
            .with_bias(false);
        let conv = config.init(&device);

        // Input: [batch=1, channels=4, height=5, width=5]
        let input = Tensor::<4>::ones([1, 4, 5, 5], &device);
        let output = conv.forward(input);

        // Same padding should preserve spatial dimensions
        assert_eq!(output.dims(), [1, 4, 5, 5]);
    }

    #[test]
    fn same_with_dilation_uses_effective_kernel() {
        let device = Default::default();
        let conv = Conv2dConfig::new([1, 1], [3, 3])
            .with_padding(PaddingConfig2d::Same)
            .with_dilation([2, 2])
            .with_bias(false)
            .init(&device);

        let output = conv.forward(Tensor::<4>::zeros([1, 1, 8, 9], &device));

        assert_eq!(output.dims(), [1, 1, 8, 9]);
    }

    #[test]
    fn display() {
        let config = Conv2dConfig::new([5, 1], [5, 5]);
        let conv = config.init(&Default::default());

        assert_eq!(
            alloc::format!("{conv}"),
            "Conv2d {ch_in: 5, ch_out: 1, stride: [1, 1], kernel_size: [5, 5], dilation: [1, 1], groups: 1, padding: Valid, params: 126}"
        );
    }

    #[test]
    #[should_panic = "Number of channels in input tensor and input channels of convolution must be equal. got: 4, expected: 5"]
    fn input_channels_mismatch() {
        let config = Conv2dConfig::new([5, 3], [3, 3]);
        let conv = config.init(&Default::default());

        let input = Tensor::<4>::zeros([1, 4, 10, 10], &Default::default());
        let _ = conv.forward(input);
    }

    #[test]
    fn asymmetric_padding_forward() {
        let device = Default::default();
        // Create conv with asymmetric padding: top=1, left=2, bottom=3, right=4
        let config = Conv2dConfig::new([2, 3], [3, 3])
            .with_padding(PaddingConfig2d::Explicit(1, 2, 3, 4))
            .with_initializer(Initializer::Constant { value: 1.0 })
            .with_bias(false);
        let conv = config.init(&device);

        // Input: [batch=1, channels=2, height=4, width=5]
        let input = Tensor::<4>::ones([1, 2, 4, 5], &device);
        let output = conv.forward(input);

        // Height: 4 + 1 + 3 = 8, output = (8 - 3) / 1 + 1 = 6
        // Width: 5 + 2 + 4 = 11, output = (11 - 3) / 1 + 1 = 9
        assert_eq!(output.dims(), [1, 3, 6, 9]);
    }

    #[test]
    fn symmetric_explicit_padding_forward() {
        let device = Default::default();
        // Create conv with symmetric explicit padding: top=2, left=2, bottom=2, right=2
        let config = Conv2dConfig::new([2, 3], [3, 3])
            .with_padding(PaddingConfig2d::Explicit(2, 2, 2, 2))
            .with_initializer(Initializer::Constant { value: 1.0 })
            .with_bias(false);
        let conv = config.init(&device);

        // Input: [batch=1, channels=2, height=4, width=5]
        let input = Tensor::<4>::ones([1, 2, 4, 5], &device);
        let output = conv.forward(input);

        // Height: 4 + 2 + 2 = 8, output = (8 - 3) / 1 + 1 = 6
        // Width: 5 + 2 + 2 = 9, output = (9 - 3) / 1 + 1 = 7
        assert_eq!(output.dims(), [1, 3, 6, 7]);
    }
}
