//! Error type shared across the crate.

/// Errors returned by coverage, burn, statistics, and parsing routines.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A caller-supplied argument or input document was invalid.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// An affine transform could not be inverted.
    #[error("singular affine transform")]
    SingularTransform,
    /// A geometry was malformed or contained non-finite coordinates.
    #[error("invalid geometry: {0}")]
    InvalidGeometry(String),
    /// A buffer did not have the length its window or grid requires.
    #[error("{what} has length {actual}, expected {expected}")]
    LengthMismatch {
        /// The buffer that was checked.
        what: &'static str,
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// A per-cell measure (coverage, weight, area, length) was negative or non-finite.
    #[error("{what} must be finite and non-negative, got {value}")]
    InvalidMeasure {
        /// The measure that was rejected.
        what: &'static str,
        /// Offending value.
        value: f64,
    },
    /// Two windows that must describe the same cells differ.
    #[error("{what} window {actual} does not match coverage window {expected}")]
    WindowMismatch {
        /// The input whose window was checked.
        what: &'static str,
        /// Required window.
        expected: crate::Window,
        /// Supplied window.
        actual: crate::Window,
    },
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
    /// A geometry exceeded one of the parse-time complexity caps.
    #[error("{what} exceeds the limit of {limit}")]
    GeometryTooComplex {
        /// The capped quantity (vertices, rings, components, nesting depth).
        what: &'static str,
        /// Configured cap.
        limit: usize,
    },
    /// An output allocation would exceed the configured cap.
    #[error("label buffer of {requested_bytes} bytes exceeds cap of {max_bytes} bytes")]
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
    /// A configured size, complexity, or allocation cap was exceeded.
    LimitExceeded,
}

impl Error {
    /// Classify this error into a high-level [`ErrorKind`] cause.
    #[inline]
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::AllocationLimitExceeded { .. }
            | Self::WindowTooLarge { .. }
            | Self::GeometryTooComplex { .. } => ErrorKind::LimitExceeded,
            _ => ErrorKind::InvalidInput,
        }
    }

    pub(crate) fn invalid(msg: impl Into<String>) -> Self {
        Self::InvalidInput(msg.into())
    }

    pub(crate) fn geometry(msg: impl Into<String>) -> Self {
        Self::InvalidGeometry(msg.into())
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
            Error::InvalidInput("x".into())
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
                mode: "fractional_foreground"
            }
            .to_string()
            .contains("Point")
        );
        let e = Error::LengthMismatch {
            what: "band",
            expected: 4,
            actual: 3,
        };
        assert_eq!(e.to_string(), "band has length 3, expected 4");
        assert_eq!(e.kind(), ErrorKind::InvalidInput);
        let e = Error::GeometryTooComplex {
            what: "vertices",
            limit: 8,
        };
        assert_eq!(e.kind(), ErrorKind::LimitExceeded);
        let wm = Error::WindowMismatch {
            what: "cell areas",
            expected: crate::Window::new(0, 0, 2, 2),
            actual: crate::Window::new(1, 1, 3, 4),
        };
        assert_eq!(
            wm.to_string(),
            "cell areas window [1..4, 1..5] (3x4) does not match coverage window [0..2, 0..2] (2x2)"
        );
    }
}
