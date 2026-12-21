use core::fmt::Debug;

/// The cause a launch failed with, as the message of the candidate's error.
pub(crate) fn cause(why: impl Debug) -> String {
    format!("{why:?}")
}

/// The error of a tile setting declining a launch for `why`.
pub(crate) fn tile_refusal(why: impl Debug) -> String {
    format!("the tile setting does not serve this problem: {why:?}")
}
