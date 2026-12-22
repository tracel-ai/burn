use burn::tensor::{Device, ExternalDeviceError, Tensor};
use burn_flex::{Flex, FlexDevice};

fn main() -> Result<(), ExternalDeviceError> {
    let device = Device::external::<Flex>(FlexDevice)?;
    let x = Tensor::<1>::from_floats([1.0, 2.0], &device);
    println!("{}", x.clone() * x);
    Ok(())
}
