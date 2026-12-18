use std::{f32::consts::FRAC_PI_4, fmt::Display};

use burn::{
    data::{
        dataloader::batcher::Batcher,
        dataset::{transform::Mapper, vision::MnistItem},
    },
    prelude::*,
    vision::Transform2D,
};
use rand::RngExt;

// Statistics for MNIST pixels scaled to [0, 1].
// https://github.com/pytorch/examples/blob/54f4572509891883a947411fd7239237dd2a39c3/mnist/main.py#L122
const MEAN: f32 = 0.1307;
const STD_DEV: f32 = 0.3081;

#[derive(Clone, Debug, Default)]
pub struct MnistBatcher {}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "capture", derive(burn::tensor::GraphValue))]
pub struct MnistBatch {
    pub images: Tensor<3>,
    pub targets: Tensor<1, Int>,
}

// Without per-image augmentation we can prepare both tensors in one pass over the batch.
impl Batcher<MnistItem, MnistBatch> for MnistBatcher {
    fn batch(&self, items: Vec<MnistItem>, device: &Device) -> MnistBatch {
        let size = items.len();
        let mut images = Vec::with_capacity(size * 28 * 28);
        let mut targets = Vec::with_capacity(size);
        for item in &items {
            images.extend(
                item.image
                    .as_flattened()
                    .iter()
                    .map(|pixel| (pixel / 255.0 - MEAN) / STD_DEV),
            );
            targets.push(i64::from(item.label));
        }
        MnistBatch {
            images: Tensor::from_data(TensorData::new(images, [size, 28, 28]), device),
            targets: Tensor::from_data(TensorData::new(targets, [size]), device),
        }
    }
}

impl Batcher<MnistItemPrepared, MnistBatch> for MnistBatcher {
    fn batch(&self, items: Vec<MnistItemPrepared>, device: &Device) -> MnistBatch {
        let images = items.iter().map(|item| item.image.clone()).collect();

        let targets = items
            .iter()
            .map(|item| {
                Tensor::<1, Int>::from_data(TensorData::from([item.label as i64]), &Device::flex())
            })
            .collect();

        let images = Tensor::cat(images, 0);
        let images = Tensor::from_data(images.into_data(), device);

        let targets = Tensor::cat(targets, 0);
        let targets = Tensor::from_data(targets.into_data(), device);

        MnistBatch { images, targets }
    }
}

#[derive(Clone, Debug, Copy)]
pub enum Transform {
    Translate,
    Shear,
    Scale,
    Rotation,
}

impl Display for Transform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Transform::Translate => f.write_str("Tr"),
            Transform::Shear => f.write_str("Sr"),
            Transform::Scale => f.write_str("Sc"),
            Transform::Rotation => f.write_str("Rot"),
        }
    }
}

#[derive(Default)]
pub struct MnistMapper {
    transforms: Vec<Transform>,
}

impl MnistMapper {
    pub fn transform(mut self, transforms: &[Transform]) -> Self {
        for t in transforms {
            self.transforms.push(*t);
        }
        self
    }
    pub fn translate(mut self) -> Self {
        self.transforms.push(Transform::Translate);
        self
    }
    pub fn shear(mut self) -> Self {
        self.transforms.push(Transform::Shear);
        self
    }
    pub fn scale(mut self) -> Self {
        self.transforms.push(Transform::Scale);
        self
    }
    pub fn rotation(mut self) -> Self {
        self.transforms.push(Transform::Rotation);
        self
    }
}

impl Mapper<MnistItem, MnistItemPrepared> for MnistMapper {
    fn map(&self, item: &MnistItem) -> MnistItemPrepared {
        prepare_image(&self.transforms, item.clone())
    }
}

#[derive(Clone, Debug)]
pub struct MnistItemPrepared {
    image: Tensor<3>,
    label: u8,
}

fn prepare_image(transforms: &[Transform], item: MnistItem) -> MnistItemPrepared {
    let data = TensorData::from(item.image);
    let tensor = Tensor::<2>::from_data(data.convert::<f32>(), &Device::flex());
    let tensor = tensor.reshape([1, 28, 28]);

    let tensor = ((tensor / 255) - MEAN) / STD_DEV;
    let tensor = if !transforms.is_empty() {
        mangle_image_batch(transforms, tensor)
    } else {
        tensor
    };

    MnistItemPrepared {
        image: tensor,
        label: item.label,
    }
}

/// Mange the image by applying small random transformations to augment the dataset.
///
/// * `images` - The images with shape [batch size, height, width]
///
/// ## Return
///
/// The transformed images tensor with shape [batch size, height, width]
fn mangle_image_batch(transforms: &[Transform], images: Tensor<3>) -> Tensor<3> {
    let mut rng = rand::rng();

    let transforms = transforms.iter().map(|transform| match transform {
        Transform::Translate => {
            Transform2D::translation(rng.random_range(-0.2..0.2), rng.random_range(-0.2..0.2))
        }
        Transform::Shear => Transform2D::shear(
            rng.random_range(-0.6..0.6),
            rng.random_range(-0.6..0.6),
            0.0,
            0.0,
        ),
        Transform::Scale => Transform2D::scale(
            rng.random_range(0.6..1.5),
            rng.random_range(0.6..1.5),
            0.0,
            0.0,
        ),
        Transform::Rotation => {
            Transform2D::rotation(rng.random_range(-FRAC_PI_4..FRAC_PI_4), 0.0, 0.0)
        }
    });

    Transform2D::composed(transforms)
        .transform(images.unsqueeze_dim::<4>(1))
        .squeeze_dims::<3>(&[1])
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Tolerance;

    #[test]
    fn raw_batches_match_unaugmented_mapped_batches() {
        let device = Device::flex();
        let mut items = vec![
            MnistItem {
                image: [[0.; 28]; 28],
                label: 7,
            },
            MnistItem {
                image: [[255.; 28]; 28],
                label: 2,
            },
        ];
        items[0].image[4][11] = 127.;
        let mapper = MnistMapper::default();
        let prepared: Vec<MnistItemPrepared> = items.iter().map(|x| mapper.map(x)).collect();
        let batcher = MnistBatcher::default();
        let expected = batcher.batch(prepared, &device);
        let actual = batcher.batch(items, &device);
        actual
            .images
            .into_data()
            .assert_approx_eq::<f32>(&expected.images.into_data(), Tolerance::absolute(1e-6));
        actual
            .targets
            .into_data()
            .assert_eq(&expected.targets.into_data(), true);
    }
}
