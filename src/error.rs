//! Error type shared across the crate.

/// Errors returned by coverage, burn, reducer, and parsing routines.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A caller-supplied argument or input document was invalid.
    #[error("invalid input: {0}")]
    BadRequest(String),
    /// An affine transform could not be inverted.
    #[error("singular affine transform")]
    SingularTransform,
    /// A geometry was malformed or contained non-finite coordinates.
    #[error("invalid geometry: {0}")]
    InvalidGeometry(String),
    /// A feature class id was not representable or out of range.
    #[error("invalid class id {value} (expected 0..{num_classes})")]
    InvalidClassId {
        /// Offending raw value.
        value: String,
        /// Number of classes expected.
        num_classes: usize,
    },
    /// A geometry kind is not supported by the selected burn mode.
    #[error("unsupported geometry {kind} for burn mode {mode}")]
    UnsupportedGeometry {
        /// Geometry kind name.
        kind: &'static str,
        /// Burn mode name.
        mode: &'static str,
    },
    /// An output allocation would exceed the configured cap.
    #[error("burned label tensor size {requested_bytes} bytes exceeds cap {max_bytes} bytes")]
    AllocationLimitExceeded {
        /// Bytes required.
        requested_bytes: usize,
        /// Configured cap in bytes.
        max_bytes: usize,
    },
    /// A raster window's cell count overflows `usize` or exceeds the configured cap.
    #[error("raster window {width}x{height} exceeds cap of {max_cells} cells")]
    WindowTooLarge {
        /// Requested window width in cells.
        width: usize,
        /// Requested window height in cells.
        height: usize,
        /// Configured cap on `width * height`.
        max_cells: usize,
    },
}

/// High-level cause classification for [`Error`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Malformed or invalid caller input.
    InvalidInput,
    /// A configured size / allocation cap was exceeded.
    LimitExceeded,
}

impl Error {
    /// Classify this error into a high-level [`ErrorKind`] cause.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::AllocationLimitExceeded { .. } | Self::WindowTooLarge { .. } => {
                ErrorKind::LimitExceeded
            }
            _ => ErrorKind::InvalidInput,
        }
    }
}

/// Crate-wide result alias.
pub type Result<T, E = Error> = std::result::Result<T, E>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_messages_are_informative() {
        assert!(
            Error::BadRequest("x".into())
                .to_string()
                .contains("invalid input")
        );
        assert_eq!(
            Error::SingularTransform.to_string(),
            "singular affine transform"
        );
        assert!(
            Error::InvalidClassId {
                value: "99".into(),
                num_classes: 10
            }
            .to_string()
            .contains("0..10")
        );
        assert!(
            Error::AllocationLimitExceeded {
                requested_bytes: 2048,
                max_bytes: 1024
            }
            .to_string()
            .contains("2048")
        );
        assert!(
            Error::UnsupportedGeometry {
                kind: "Point",
                mode: "ExactFractional"
            }
            .to_string()
            .contains("Point")
        );
    }
}
