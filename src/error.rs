//! Error taxonomy and exit codes for `maskctl`.

use serde_json::{Map, Value, json};
use thiserror::Error;

pub const EXIT_OK: i32 = 0;
pub const EXIT_ERROR: i32 = 1;
pub const EXIT_USAGE: i32 = 2;
pub const EXIT_REJECTED: i32 = 3;

pub type Result<T> = std::result::Result<T, MaskctlError>;

#[derive(Debug, Error)]
pub enum MaskctlError {
    #[error("{message}")]
    WorkspaceNotFound { message: String },

    #[error("{message}")]
    NotFound { message: String, details: Value },

    #[error("{message}")]
    Usage { message: String, details: Value },

    #[error("{message}")]
    InvalidFormat { message: String, details: Value },

    #[error("{message}")]
    Rejected {
        code: &'static str,
        message: String,
        details: Value,
    },

    #[error("{message}")]
    BranchHeadMoved { message: String, details: Value },

    #[error("{message}")]
    StaleSelection { message: String, details: Value },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("{0}")]
    Internal(String),
}

impl MaskctlError {
    pub fn workspace_not_found(msg: impl Into<String>) -> Self {
        Self::WorkspaceNotFound {
            message: msg.into(),
        }
    }

    pub fn not_found(msg: impl Into<String>) -> Self {
        Self::NotFound {
            message: msg.into(),
            details: Value::Null,
        }
    }

    pub fn not_found_with(msg: impl Into<String>, details: Value) -> Self {
        Self::NotFound {
            message: msg.into(),
            details,
        }
    }

    pub fn usage(msg: impl Into<String>) -> Self {
        Self::Usage {
            message: msg.into(),
            details: Value::Null,
        }
    }

    pub fn usage_with(msg: impl Into<String>, details: Value) -> Self {
        Self::Usage {
            message: msg.into(),
            details,
        }
    }

    pub fn invalid_format(msg: impl Into<String>) -> Self {
        Self::InvalidFormat {
            message: msg.into(),
            details: Value::Null,
        }
    }

    pub fn rejected(code: &'static str, msg: impl Into<String>, details: Value) -> Self {
        Self::Rejected {
            code,
            message: msg.into(),
            details,
        }
    }

    pub fn branch_head_moved(msg: impl Into<String>, details: Value) -> Self {
        Self::BranchHeadMoved {
            message: msg.into(),
            details,
        }
    }

    pub fn stale_selection(msg: impl Into<String>, details: Value) -> Self {
        Self::StaleSelection {
            message: msg.into(),
            details,
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            Self::WorkspaceNotFound { .. } => "workspace_not_found",
            Self::NotFound { .. } => "not_found",
            Self::Usage { .. } => "usage",
            Self::InvalidFormat { .. } => "invalid_format",
            Self::Rejected { code, .. } => code,
            Self::BranchHeadMoved { .. } => "branch_head_moved",
            Self::StaleSelection { .. } => "stale_selection",
            Self::Io(_) => "io_error",
            Self::Json(_) => "json_error",
            Self::Internal(_) => "internal",
        }
    }

    pub fn exit_code(&self) -> i32 {
        match self {
            Self::Usage { .. } | Self::InvalidFormat { .. } | Self::Json(_) => EXIT_USAGE,
            Self::Rejected { .. } => EXIT_REJECTED,
            Self::WorkspaceNotFound { .. }
            | Self::NotFound { .. }
            | Self::BranchHeadMoved { .. }
            | Self::StaleSelection { .. }
            | Self::Io(_)
            | Self::Internal(_) => EXIT_ERROR,
        }
    }

    pub fn to_json(&self) -> Value {
        let mut map = Map::new();
        map.insert("code".into(), json!(self.code()));
        map.insert("message".into(), json!(self.to_string()));
        let details = match self {
            Self::NotFound { details, .. }
            | Self::Usage { details, .. }
            | Self::InvalidFormat { details, .. }
            | Self::Rejected { details, .. }
            | Self::BranchHeadMoved { details, .. }
            | Self::StaleSelection { details, .. } => details,
            _ => &Value::Null,
        };
        if let Value::Object(obj) = details {
            for (k, v) in obj {
                map.insert(k.clone(), v.clone());
            }
        }
        Value::Object(map)
    }
}
