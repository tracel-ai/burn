use super::*;
use burn_tensor::Transaction;

// https://github.com/tracel-ai/burn/issues/4021
#[test]
fn should_support_transaction() {
    // The original reproduction used 261120 rows, but the regression only requires reading the
    // transposed (non-contiguous) 408x408 matmul output through a transaction.
    let rows = 32;
    let cols = 408;

    let device = Default::default();

    let j = TestTensor::<2>::zeros([rows, cols], &device);
    let jt = j.clone().transpose();

    let g = jt.matmul(j);

    let g = g.transpose();
    let expected = g.to_data();

    assert_eq!(g.shape().dims(), [cols, cols]);

    // Fails
    let [data] = Transaction::default()
        .register(g)
        .execute()
        .try_into()
        .unwrap();

    // check byte equality
    assert_eq!(data, expected);
}

#[test]
fn should_execute_transaction_async_in_registration_order() {
    fn assert_send_static<F: core::future::Future + Send + 'static>(fut: F) -> F {
        fut
    }

    let device = Default::default();

    let empty =
        burn_tensor::read_sync(assert_send_static(Transaction::default().execute_async())).unwrap();
    assert!(empty.is_empty());

    let float_t = TestTensor::<1>::from_data([1.5, -2.5], &device);
    let int_t = TestTensorInt::<1>::from_data([3, 7], &device);
    let bool_t = TestTensorBool::<1>::from_data([true, false], &device);

    let expected_float = float_t.to_data();
    let expected_int = int_t.to_data();
    let expected_bool = bool_t.to_data();

    let fut = assert_send_static(
        Transaction::default()
            .register(int_t)
            .register(bool_t)
            .register(float_t)
            .execute_async(),
    );
    let [int_data, bool_data, float_data] = burn_tensor::read_sync(fut)
        .unwrap()
        .try_into()
        .expect("three registered tensors");

    assert_eq!(int_data, expected_int);
    assert_eq!(bool_data, expected_bool);
    assert_eq!(float_data, expected_float);
}
