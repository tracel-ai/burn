use crate::Initializer;
use alloc::format;

use crate::modules::bounds;
use burn::instrument::{self, Bounds, compute};
use burn::tensor::module::conv_transpose_output_size;
use burn_core as burn;

use crate::conv::checks;
use burn::config::Config;
use burn::module::Content;
use burn::module::DisplaySettings;
use burn::module::Module;
use burn::module::ModuleDisplay;
use burn::module::Param;
use burn::tensor::Device;
use burn::tensor::Tensor;
use burn::tensor::module::conv_transpose2d;
use burn::tensor::ops::ConvTransposeOptions;

/// Configuration to create an [2D transposed convolution](ConvTranspose2d) layer
/// using the [init function](ConvTranspose2dConfig::init).
#[derive(Config, Debug)]
pub struct ConvTranspose2dConfig {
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
    #[config(default = "[0, 0]")]
    pub padding: [usize; 2],
    /// The padding output configuration.
    #[config(default = "[0, 0]")]
    pub padding_out: [usize; 2],
    /// If bias should be added to the output.
    #[config(default = true)]
    pub bias: bool,
    /// The type of function used to initialize neural network parameters
    #[config(
        default = "Initializer::KaimingUniform{gain:1.0/num_traits::Float::sqrt(3.0),fan_out_only:false}"
    )]
    pub initializer: Initializer,
}

/// Applies a 2D transposed convolution over input tensors.
#[derive(Module, Debug)]
#[module(custom_display)]
pub struct ConvTranspose2d {
    /// Tensor of shape `[channels_in, channels_out / groups, kernel_size_1, kernel_size_2]`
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
    /// Padding configuration.
    pub padding: [usize; 2],
    /// Padding output configuration.
    pub padding_out: [usize; 2],
    /// Number of channels.
    pub channels: [usize; 2],
}

impl ModuleDisplay for ConvTranspose2d {
    fn custom_settings(&self) -> Option<DisplaySettings> {
        DisplaySettings::new()
            .with_new_line_after_attribute(false)
            .optional()
    }

    fn custom_content(&self, content: Content) -> Option<Content> {
        content
            .add("channels", &format!("{:?}", self.channels))
            .add("stride", &format!("{:?}", self.stride))
            .add("kernel_size", &format!("{:?}", self.kernel_size))
            .add("dilation", &format!("{:?}", self.dilation))
            .add("groups", &self.groups)
            .add("padding", &format!("{:?}", self.padding))
            .add("padding_out", &format!("{:?}", self.padding_out))
            .optional()
    }
}

impl ConvTranspose2dConfig {
    /// Initialize a new [conv transpose 2d](ConvTranspose2d) module.
    pub fn init(&self, device: &Device) -> ConvTranspose2d {
        checks::checks_channels_div_groups(self.channels[0], self.channels[1], self.groups);

        let shape = [
            self.channels[0],
            self.channels[1] / self.groups,
            self.kernel_size[0],
            self.kernel_size[1],
        ];

        let fan_in = self.channels[1] / self.groups * self.kernel_size.iter().product::<usize>();
        let weight = self
            .initializer
            .init_with(shape, Some(fan_in), None, device);
        let mut bias = None;

        if self.bias {
            bias = Some(
                self.initializer
                    .init_with([self.channels[1]], Some(fan_in), None, device),
            );
        }

        ConvTranspose2d {
            weight,
            bias,
            stride: self.stride,
            kernel_size: self.kernel_size,
            dilation: self.dilation,
            groups: self.groups,
            padding: self.padding,
            padding_out: self.padding_out,
            channels: self.channels,
        }
    }
}

impl ConvTranspose2d {
    /// The options the transposed convolution runs with.
    fn options(&self) -> ConvTransposeOptions<2> {
        ConvTransposeOptions::new(
            self.stride,
            self.padding,
            self.padding_out,
            self.dilation,
            self.groups,
        )
    }

    /// None where the transposed convolution cannot size its output, which it rejects.
    fn bounds(&self, input: &Tensor<4>) -> Option<Bounds> {
        let weight = self.weight.val();
        let output_size =
            conv_transpose_output_size(bounds::spatial(input), &weight.shape(), &self.options())?;
        Some(bounds::transposed_convolution(
            input,
            &weight,
            &self.bias,
            self.groups,
            output_size,
        ))
    }

    /// The weight's gradient reads the whole input.
    fn backward_bounds(&self, input: &Tensor<4>) -> Option<Bounds> {
        Some(bounds::product_backward(
            self.bounds(input)?,
            input,
            instrument::tensor_bytes(input),
            &self.weight.val(),
            &self.bias,
        ))
    }

    /// Applies the forward pass on the input tensor.
    ///
    /// See also [conv_transpose2d](burn::tensor::module::conv_transpose2d).
    ///
    /// # Shapes
    ///
    /// - input: `[batch_size, channels_in, height_in, width_in]`
    /// - output: `[batch_size, channels_out, height_out, width_out]`
    #[compute(bounds = Self::bounds, backward = Self::backward_bounds)]
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        conv_transpose2d(
            input,
            self.weight.val(),
            self.bias.as_ref().map(|bias| bias.val()),
            self.options(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;
    use burn::tensor::{ElementConversion, Tolerance};
    type FT = f32;

    /// A transposed convolution multiply-adds each input into its window, as many as the
    /// convolution it transposes, and writes the output its stride sizes.
    #[cfg(feature = "std")]
    #[test]
    fn a_transposed_convolution_declares_its_floor() {
        let device = Default::default();
        let conv = ConvTranspose2dConfig::new([4, 6], [3, 2])
            .with_stride([2, 1])
            .with_groups(2)
            .init(&device);
        let input = Tensor::<4>::zeros([2, 4, 3, 4], &device);
        let mut output = None;

        let recorded = crate::recording::recorded(|| {
            output = Some(conv.forward(input));
        });

        // The weight is `[4, 6 / 2, 3, 2]` and the output `[2, 6, 7, 5]`.
        let output = output.unwrap();
        assert_eq!(output.dims(), [2, 6, 7, 5]);
        assert_eq!(recorded.lines(), ["conv transpose2d"]);
        assert_eq!(
            recorded.declared("conv transpose2d"),
            Some(Bounds {
                read: (2 * 4 * 3 * 4 + 4 * 3 * 3 * 2 + 6) * 4,
                write: burn::instrument::tensor_bytes(&output),
                flops: 2 * (2 * 4 * 3 * 4) * 3 * 3 * 2,
            })
        );
    }

    #[test]
    fn initializer_default() {
        let device = Device::default();
        device.seed(0);

        let config = ConvTranspose2dConfig::new([5, 1], [5, 5]);
        let k = (config.channels[1] * config.kernel_size[0] * config.kernel_size[1]) as f64;
        let k = (config.groups as f64 / k).sqrt().elem::<FT>();
        let conv = config.init(&device);

        conv.weight.to_data().assert_within_range(-k..k);
    }

    #[test]
    fn initializer_zeros() {
        let device = Device::default();
        device.seed(0);

        let config =
            ConvTranspose2dConfig::new([5, 2], [5, 5]).with_initializer(Initializer::Zeros);
        let conv = config.init(&device);

        assert_eq!(config.initializer, Initializer::Zeros);
        conv.weight.to_data().assert_approx_eq::<FT>(
            &TensorData::zeros::<f32, _>(conv.weight.shape()),
            Tolerance::default(),
        );
    }

    #[test]
    fn display() {
        let config = ConvTranspose2dConfig::new([5, 2], [5, 5]);
        let conv = config.init(&Default::default());

        assert_eq!(
            format!("{conv}"),
            "ConvTranspose2d {channels: [5, 2], stride: [1, 1], kernel_size: [5, 5], dilation: [1, 1], groups: 1, padding: [0, 0], padding_out: [0, 0], params: 252}"
        );
    }

    #[test]
    #[should_panic = "Number of channels in input tensor and input channels of convolution must be equal. got: 4, expected: 5"]
    fn input_channels_mismatch() {
        let config = ConvTranspose2dConfig::new([5, 3], [3, 3]);
        let conv = config.init(&Default::default());

        let input = Tensor::<4>::zeros([1, 4, 10, 10], &Default::default());
        let _ = conv.forward(input);
    }
}
