use crate::Initializer;
use burn_core as burn;

use alloc::vec::Vec;

use super::{PositionWiseFeedForward, PositionWiseFeedForwardConfig};
use crate::modules::bounds;
use crate::modules::role::Role;
use crate::{
    Dropout, DropoutConfig, LayerNorm, LayerNormConfig,
    activation::ActivationConfig,
    attention::{MhaCache, MhaInput, MultiHeadAttention, MultiHeadAttentionConfig},
    cache::TensorCache,
};
use burn::config::Config;
use burn::instrument::{self, Bounds, compute};
use burn::module::{Content, DisplaySettings, Module, ModuleDisplay};
use burn::tensor::{Bool, Device, Tensor};

/// Configuration to create a [Transformer Encoder](TransformerEncoder) layer using the [init function](TransformerEncoderConfig::init).
#[derive(Config, Debug)]
pub struct TransformerEncoderConfig {
    /// The size of the model.
    pub d_model: usize,
    /// The size of the position-wise feed-forward network.
    pub d_ff: usize,
    /// The number of attention heads.
    pub n_heads: usize,
    /// The number of layers.
    pub n_layers: usize,
    /// The dropout rate. Default: 0.1
    #[config(default = 0.1)]
    pub dropout: f64,
    /// Layer norm will be applied first instead of after the other modules.
    #[config(default = false)]
    pub norm_first: bool,
    /// Use "quiet softmax" instead of regular softmax.
    ///
    /// - Usage may improve performance by allowing attention heads to deposit no information (if the sequence contains no information relevant to that head).
    /// - Usage may reduce the entropy of weights in the model, enhancing quantization and compression.
    ///
    /// Reference: <https://www.evanmiller.org/attention-is-off-by-one.html>
    #[config(default = false)]
    pub quiet_softmax: bool,
    /// The type of function used to initialize neural network parameters
    #[config(
        default = "Initializer::KaimingUniform{gain:1.0/num_traits::Float::sqrt(3.0), fan_out_only:false}"
    )]
    pub initializer: Initializer,
    /// The activation function used in the position-wise feed-forward network. Default: Gelu
    #[config(default = "ActivationConfig::Gelu")]
    pub activation: ActivationConfig,
    /// The epsilon value for layer normalization. Default: 1e-5
    #[config(default = 1e-5)]
    pub layer_norm_eps: f64,
}

/// The transformer encoder module as describe in the paper [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
///
/// # Params
///
/// - layers: transformer encoder layers with `d_model` input and output features.
///
/// Should be created using [TransformerEncoderConfig]
#[derive(Module, Debug)]
#[module(custom_display)]
pub struct TransformerEncoder {
    /// The transformer encoder layers.
    pub layers: Vec<TransformerEncoderLayer>,

    /// The size of the model.
    pub d_model: usize,

    /// The size of the position-wise feed-forward network.
    pub d_ff: usize,

    /// The number of attention heads.
    pub n_heads: usize,

    /// The number of layers.
    pub n_layers: usize,

    /// The dropout rate. Default: 0.1
    pub dropout: f64,

    /// Layer norm will be applied first instead of after the other modules.
    pub norm_first: bool,

    /// Use "quiet softmax" instead of regular softmax.
    pub quiet_softmax: bool,
}

impl ModuleDisplay for TransformerEncoder {
    fn custom_settings(&self) -> Option<DisplaySettings> {
        DisplaySettings::new()
            .with_new_line_after_attribute(false)
            .optional()
    }

    fn custom_content(&self, content: Content) -> Option<Content> {
        content
            .add("d_model", &self.d_model)
            .add("d_ff", &self.d_ff)
            .add("n_heads", &self.n_heads)
            .add("n_layers", &self.n_layers)
            .add("dropout", &self.dropout)
            .add("norm_first", &self.norm_first)
            .add("quiet_softmax", &self.quiet_softmax)
            .optional()
    }
}

/// [Transformer Encoder](TransformerEncoder) forward pass input argument.
#[derive(Debug)]
pub struct TransformerEncoderInput {
    tensor: Tensor<3>,
    mask_pad: Option<Tensor<2, Bool>>,
    mask_attn: Option<Tensor<3, Bool>>,
}

impl TransformerEncoderInput {
    /// Create a [transformer encoder](TransformerEncoder) input argument.
    pub fn new(tensor: Tensor<3>) -> Self {
        Self {
            tensor,
            mask_pad: None,
            mask_attn: None,
        }
    }

    /// Register the padding mask.
    pub fn mask_pad(mut self, mask_pad: Tensor<2, Bool>) -> Self {
        self.mask_pad = Some(mask_pad);
        self
    }

    /// Register the attention mask.
    pub fn mask_attn(mut self, mask_attn: Tensor<3, Bool>) -> Self {
        self.mask_attn = Some(mask_attn);
        self
    }
}
impl TransformerEncoderConfig {
    /// Initialize a new [transformer encoder](TransformerEncoder) module.
    pub fn init(&self, device: &Device) -> TransformerEncoder {
        let layers = (0..self.n_layers)
            .map(|_| TransformerEncoderLayer::new(self, device))
            .collect::<Vec<_>>();

        TransformerEncoder {
            layers,
            d_model: self.d_model,
            d_ff: self.d_ff,
            n_heads: self.n_heads,
            n_layers: self.n_layers,
            dropout: self.dropout,
            norm_first: self.norm_first,
            quiet_softmax: self.quiet_softmax,
        }
    }
}

impl TransformerEncoder {
    /// The floor for the encoder alone: read its input, masks and every layer's parameters once,
    /// write its output once, with every layer's arithmetic.
    fn bounds(&self, input: &TransformerEncoderInput) -> Bounds {
        Bounds {
            read: instrument::tensor_bytes(&input.tensor)
                + bounds::masks(&input.mask_pad, &input.mask_attn)
                + bounds::parameters(self),
            write: instrument::tensor_bytes(&input.tensor),
            flops: self
                .layers
                .iter()
                .map(|layer| layer.flops(&input.tensor))
                .sum(),
            fp4_flops: 0,
        }
    }

    /// Applies the forward pass on the input tensor.
    ///
    /// # Shapes
    ///
    /// - tensor: `[batch_size, seq_length, d_model]`
    /// - output: `[batch_size, seq_length, d_model]`
    #[compute(bounds = Self::bounds)]
    pub fn forward(&self, input: TransformerEncoderInput) -> Tensor<3> {
        let mut x = input.tensor;

        for layer in self.layers.iter() {
            x = layer.forward(x, input.mask_pad.clone(), input.mask_attn.clone());
        }

        x
    }
    /// Applies the forward pass on the input tensor using autoregressive cache.
    ///
    /// # Shapes
    ///
    /// - tensor: `[batch_size, seq_length, d_model]`
    /// - output: `[batch_size, seq_length, d_model]`
    #[compute]
    pub fn forward_autoregressive_inference(
        &self,
        input: TransformerEncoderInput,
        cache: &mut TransformerEncoderAutoregressiveCache,
    ) -> Tensor<3> {
        let mut x = input.tensor;

        for i in 0..self.layers.len() {
            let layer = self.layers.get(i).unwrap();
            let cache = cache.layers.get_mut(i).unwrap();

            x = layer.forward_autoregressive_inference(
                x,
                input.mask_pad.clone(),
                input.mask_attn.clone(),
                cache,
            );
        }

        x
    }

    /// Create an empty autoregressive cache.
    pub fn new_autoregressive_cache(&self) -> TransformerEncoderAutoregressiveCache {
        TransformerEncoderAutoregressiveCache::empty(self.layers.len())
    }
}

/// Transformer encoder layer module.
#[derive(Module, Debug)]
pub struct TransformerEncoderLayer {
    /// Multi-head self-attention sub-layer.
    pub mha: MultiHeadAttention,
    /// Position-wise feed-forward sub-layer.
    pub pwff: PositionWiseFeedForward,
    /// Layer normalization applied around the feed-forward sub-layer.
    pub norm_1: LayerNorm,
    /// Layer normalization applied around the attention sub-layer.
    pub norm_2: LayerNorm,
    /// Dropout module applied to residual connections.
    pub dropout: Dropout,
    /// If `true`, apply layer normalization before sub-layers (pre-norm),
    /// otherwise apply it after (post-norm).
    pub norm_first: bool,
}

impl TransformerEncoderLayer {
    /// The floor for the layer alone: read its input, masks and parameters once, write its output
    /// once, with its attention's and feed-forward's arithmetic. Every activation between them is
    /// what a fuser keeps out of memory.
    fn bounds(
        &self,
        input: &Tensor<3>,
        mask_pad: &Option<Tensor<2, Bool>>,
        mask_attn: &Option<Tensor<3, Bool>>,
    ) -> Bounds {
        Bounds {
            read: instrument::tensor_bytes(input)
                + bounds::masks(mask_pad, mask_attn)
                + bounds::parameters(self),
            write: instrument::tensor_bytes(input),
            flops: self.flops(input),
            fp4_flops: 0,
        }
    }

    /// The layer's arithmetic over `input`: its self-attention's and its feed-forward's.
    fn flops(&self, input: &Tensor<3>) -> u64 {
        self.mha.flops(input, input) + self.pwff.bounds(input).flops
    }

    /// Create a new transformer encoder layer from the given configuration.
    pub fn new(config: &TransformerEncoderConfig, device: &Device) -> Self {
        let mha = MultiHeadAttentionConfig::new(config.d_model, config.n_heads)
            .with_initializer(config.initializer.clone())
            .with_dropout(config.dropout)
            .with_quiet_softmax(config.quiet_softmax)
            .init(device);
        let norm_1 = LayerNormConfig::new(config.d_model)
            .with_epsilon(config.layer_norm_eps)
            .init(device);
        let norm_2 = LayerNormConfig::new(config.d_model)
            .with_epsilon(config.layer_norm_eps)
            .init(device);
        let dropout = DropoutConfig::new(config.dropout).init();
        let pwff = PositionWiseFeedForwardConfig::new(config.d_model, config.d_ff)
            .with_initializer(config.initializer.clone())
            .with_dropout(config.dropout)
            .with_activation(config.activation.clone())
            .init(device);

        Self {
            mha,
            norm_1,
            norm_2,
            pwff,
            dropout,
            norm_first: config.norm_first,
        }
    }

    /// Applies the forward pass on the input tensor.
    ///
    /// # Shapes
    ///
    /// - input: `[batch_size, seq_length, d_model]`
    /// - output: `[batch_size, seq_length, d_model]`
    #[compute(bounds = Self::bounds)]
    pub fn forward(
        &self,
        input: Tensor<3>,
        mask_pad: Option<Tensor<2, Bool>>,
        mask_attn: Option<Tensor<3, Bool>>,
    ) -> Tensor<3> {
        // Multi-head attention residual path.
        let x = input;
        let mut residual_path = x.clone();

        // Normalize.
        if self.norm_first {
            residual_path = Role::ATTENTION_NORM.run(|| self.norm_2.forward(residual_path))
        }

        // Multi-head attention.
        let mut input_mhs = MhaInput::self_attn(residual_path);
        if let Some(mask_pad) = mask_pad {
            input_mhs = input_mhs.mask_pad(mask_pad);
        }
        if let Some(mask_attn) = mask_attn {
            input_mhs = input_mhs.mask_attn(mask_attn);
        }
        let residual_path = self.mha.forward(input_mhs).context;

        let residual_path = self.dropout.forward(residual_path);
        let mut x = x + residual_path;

        // Feed forward residual path.
        // Normalize.
        let residual_path = if self.norm_first {
            Role::FEED_FORWARD_NORM.run(|| self.norm_1.forward(x.clone()))
        } else {
            x = Role::ATTENTION_NORM.run(|| self.norm_1.forward(x));
            x.clone()
        };

        // Feed forward.
        let residual_path = self.pwff.forward(residual_path);
        let residual_path = self.dropout.forward(residual_path);
        let mut x = x + residual_path;

        // Main path.
        // Normalize.
        if !self.norm_first {
            x = Role::FEED_FORWARD_NORM.run(|| self.norm_2.forward(x))
        }

        x
    }

    /// Applies the forward pass using an autoregressive cache.
    #[compute]
    pub fn forward_autoregressive_inference(
        &self,
        input: Tensor<3>,
        mask_pad: Option<Tensor<2, Bool>>,
        mask_attn: Option<Tensor<3, Bool>>,
        cache: &mut TransformerEncoderLayerAutoregressiveCache,
    ) -> Tensor<3> {
        // Multi-head attention residual path.
        let x = input;
        let mut residual_path = x.clone();

        // Normalize.
        if self.norm_first {
            residual_path = cache.norm_2.forward_autoregressive(residual_path, 1, |x| {
                Role::ATTENTION_NORM.run(|| self.norm_2.forward(x))
            })
        }

        // Multi-head attention.
        let mut input_mhs = MhaInput::self_attn(residual_path);
        if let Some(mask_pad) = mask_pad {
            input_mhs = input_mhs.mask_pad(mask_pad);
        }
        if let Some(mask_attn) = mask_attn {
            input_mhs = input_mhs.mask_attn(mask_attn);
        }
        let residual_path = self.mha.forward_cache_context(input_mhs, &mut cache.mha);

        let residual_path = self.dropout.forward(residual_path);
        let mut x = x + residual_path;

        // Feed forward residual path.
        // Normalize.
        let residual_path = if self.norm_first {
            cache.norm_1.forward_autoregressive(x.clone(), 1, |x| {
                Role::FEED_FORWARD_NORM.run(|| self.norm_1.forward(x))
            })
        } else {
            x = cache.norm_1.forward_autoregressive(x, 1, |x| {
                Role::ATTENTION_NORM.run(|| self.norm_1.forward(x))
            });
            x.clone()
        };

        // Feed forward.
        let residual_path = cache
            .pwff
            .forward_autoregressive(residual_path, 1, |x| self.pwff.forward(x));
        let residual_path = self.dropout.forward(residual_path);
        let mut x = x + residual_path;

        // Main path.
        // Normalize.
        if !self.norm_first {
            x = cache.norm_2.forward_autoregressive(x, 1, |x| {
                Role::FEED_FORWARD_NORM.run(|| self.norm_2.forward(x))
            })
        }

        x
    }
}

/// Autoregressive cache for a single [Transformer Encoder Layer](TransformerEncoderLayer).
pub struct TransformerEncoderLayerAutoregressiveCache {
    /// Multi-head attention cache.
    pub mha: MhaCache,
    /// Position-wise feed-forward cache.
    pub pwff: TensorCache<3>,
    /// First layer norm cache.
    pub norm_1: TensorCache<3>,
    /// Second layer norm cache.
    pub norm_2: TensorCache<3>,
}

impl TransformerEncoderLayerAutoregressiveCache {
    /// Create an empty cache.
    pub fn empty() -> Self {
        Self {
            mha: MhaCache::autoregressive(),
            pwff: TensorCache::empty(),
            norm_1: TensorCache::empty(),
            norm_2: TensorCache::empty(),
        }
    }
}

/// Autoregressive cache for the [Transformer Encoder](TransformerEncoder) layer.
///
/// To be used during inference when decoding tokens.
pub struct TransformerEncoderAutoregressiveCache {
    layers: Vec<TransformerEncoderLayerAutoregressiveCache>,
}

impl TransformerEncoderAutoregressiveCache {
    fn empty(num_layers: usize) -> Self {
        Self {
            layers: (0..num_layers)
                .map(|_| TransformerEncoderLayerAutoregressiveCache::empty())
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An encoder layer's two norms are one type and stay two components, each named for the
    /// sublayer it normalizes around: before it with `norm_first`, after it otherwise.
    #[cfg(feature = "std")]
    #[test]
    fn an_encoder_layer_names_its_norms() {
        let device = Device::default();
        let post_norm = [
            "multi head attention (unpriced)",
            "attention norm (unpriced)",
            "position wise feed forward",
            "feed forward norm (unpriced)",
        ];
        let pre_norm = [
            "attention norm (unpriced)",
            "multi head attention (unpriced)",
            "feed forward norm (unpriced)",
            "position wise feed forward",
        ];

        for (norm_first, expected) in [(false, post_norm), (true, pre_norm)] {
            let encoder = TransformerEncoderConfig::new(8, 16, 2, 1)
                .with_norm_first(norm_first)
                .init(&device);
            let input = TransformerEncoderInput::new(Tensor::<3>::zeros([1, 3, 8], &device));

            let recorded = crate::recording::recorded(|| {
                encoder.forward(input);
            });

            // The layer's sublayers, two levels below the encoder.
            let sublayers: Vec<String> = recorded
                .lines()
                .into_iter()
                .filter_map(|line| line.strip_prefix("    ").map(str::to_string))
                .filter(|line| !line.starts_with(' '))
                .collect();
            assert_eq!(sublayers, expected, "norm_first: {norm_first}");
        }
    }

    /// An encoder, its layer and the layer's feed-forward move no more than their parts do, in
    /// either direction, and do their arithmetic.
    #[cfg(feature = "std")]
    #[test]
    fn an_encoder_moves_within_its_parts() {
        let device = Device::default();
        let encoder = TransformerEncoderConfig::new(8, 16, 2, 2).init(&device);
        let input = || Tensor::<3>::zeros([1, 3, 8], &device);
        let layer = &encoder.layers[0];

        for recorded in [
            crate::recording::recorded(|| {
                encoder.forward(TransformerEncoderInput::new(input()));
            }),
            crate::recording::recorded(|| {
                layer.forward(input(), None, None);
            }),
            crate::recording::recorded(|| {
                layer.pwff.forward(input());
            }),
        ] {
            let declared = recorded.lines()[0].clone();
            let whole = recorded
                .declared(&declared)
                .expect("the composite is priced");
            let parts = recorded.parts();
            assert!(
                whole.moves_within(parts),
                "{declared}: {whole:?} past {parts:?}"
            );
            assert!(
                whole.bytes() < parts.bytes(),
                "{declared} keeps traffic out of memory"
            );
            assert_eq!(whole.flops, parts.flops, "{declared}");
        }
    }
    use crate::attention::generate_autoregressive_mask;
    use burn::tensor::Distribution;
    use burn::tensor::Tolerance;
    type FT = f32;

    #[test]
    fn test_autoregressive_norm_last() {
        let [d_model, d_ff, n_heads, num_layers] = [12, 24, 2, 3];
        test_autoregressive(
            TransformerEncoderConfig::new(d_model, d_ff, n_heads, num_layers)
                .with_norm_first(false),
        )
    }

    #[test]
    fn test_autoregressive_norm_first() {
        let [d_model, d_ff, n_heads, num_layers] = [12, 24, 2, 3];
        test_autoregressive(
            TransformerEncoderConfig::new(d_model, d_ff, n_heads, num_layers).with_norm_first(true),
        )
    }

    fn test_autoregressive(config: TransformerEncoderConfig) {
        let [batch_size, seq_length, d_model] = [3, 4, config.d_model];
        let device = Default::default();
        let transformer = config.init(&device);

        let tensor = Tensor::<3>::random(
            [batch_size, seq_length, d_model],
            Distribution::Default,
            &device,
        );
        let mask_attn = generate_autoregressive_mask(batch_size, seq_length, &tensor.device());
        let input = TransformerEncoderInput::new(tensor.clone()).mask_attn(mask_attn);

        let output_1 = transformer.forward(input);
        let mut output_2 = Vec::new();
        let mut cache = transformer.new_autoregressive_cache();

        for i in 1..seq_length + 1 {
            let tensor = tensor.clone().slice([0..batch_size, 0..i, 0..d_model]);
            let input = TransformerEncoderInput::new(tensor.clone());
            let next_tok = transformer
                .forward_autoregressive_inference(input, &mut cache)
                .slice([0..batch_size, i - 1..i, 0..d_model]);
            output_2.push(next_tok);
        }

        let output_2 = Tensor::cat(output_2, 1);

        output_1
            .into_data()
            .assert_approx_eq::<FT>(&output_2.into_data(), Tolerance::permissive());
    }

    #[test]
    fn display() {
        let config = TransformerEncoderConfig::new(2, 4, 2, 3);
        let transformer = config.init(&Default::default());

        assert_eq!(
            alloc::format!("{transformer}"),
            "TransformerEncoder {d_model: 2, d_ff: 4, n_heads: 2, \
            n_layers: 3, dropout: 0.1, norm_first: false, quiet_softmax: false, params: 162}"
        );
    }
}
