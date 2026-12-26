//! The typed refusal that every failure response carries.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::protocol::wire::{literals, JsonMap};

literals! {
    /// What kind of failure it was. The set is closed: an older reader cannot
    /// read a category it does not know, so a new failure is a new code.
    ErrorCategory {
        Selection = "selection",
        Authentication = "authentication",
        Authorization = "authorization",
        ResourceLifecycle = "resource_lifecycle",
        Domain = "domain",
        Dependency = "dependency",
        EngineLifecycle = "engine_lifecycle",
        Protocol = "protocol",
        ProtocolTransport = "protocol_transport",
        DaemonInternal = "daemon_internal",
    }

    /// Whether the caller may send the request again.
    RetryPosture {
        Safe = "safe",
        Unsafe = "unsafe",
        Unknown = "unknown",
        NotApplicable = "not_applicable",
    }
}

impl ErrorCategory {
    const fn default_retry_posture(self) -> RetryPosture {
        match self {
            Self::Dependency
            | Self::ResourceLifecycle
            | Self::ProtocolTransport
            | Self::DaemonInternal => RetryPosture::Unknown,
            Self::Selection
            | Self::Authentication
            | Self::Authorization
            | Self::Domain
            | Self::EngineLifecycle
            | Self::Protocol => RetryPosture::NotApplicable,
        }
    }
}

/// A failure as it crosses the protocol. A reader refuses any other field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundaryError {
    pub code: String,
    pub message: String,
    pub details: JsonMap,
    #[serde(deserialize_with = "present")]
    pub recommended_next_action: Option<String>,
    pub retry_posture: RetryPosture,
    pub category: ErrorCategory,
}

/// Refuses an absent key, which serde would read as `None`.
pub(crate) fn present<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::deserialize(deserializer)
}

impl BoundaryError {
    pub fn new(
        category: ErrorCategory,
        code: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            details: JsonMap::new(),
            recommended_next_action: None,
            retry_posture: category.default_retry_posture(),
            category,
        }
    }

    pub fn protocol(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(ErrorCategory::Protocol, code, message)
    }

    pub fn domain(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(ErrorCategory::Domain, code, message)
    }

    pub fn selection(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(ErrorCategory::Selection, code, message)
    }

    #[must_use]
    pub fn detail(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.details.insert(key.to_owned(), value.into());
        self
    }

    #[must_use]
    pub fn next_action(mut self, action: impl Into<String>) -> Self {
        self.recommended_next_action = Some(action.into());
        self
    }

    #[must_use]
    pub fn retry(mut self, posture: RetryPosture) -> Self {
        self.retry_posture = posture;
        self
    }
}
