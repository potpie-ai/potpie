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
    /// Stable identifier for programmatic handling.
    pub code: String,
    /// Explanation suitable for display.
    pub message: String,
    /// Structured diagnostic values.
    pub details: JsonMap,
    /// Suggested recovery step.
    #[serde(deserialize_with = "present")]
    pub recommended_next_action: Option<String>,
    /// Whether and how to repeat the operation.
    pub retry_posture: RetryPosture,
    /// Failure class used for transport status.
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
    /// Builds an error with a category, code, and explanation.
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

    /// Reports an invalid wire exchange.
    pub fn protocol(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(ErrorCategory::Protocol, code, message)
    }

    /// Reports a failure of an application rule.
    pub fn domain(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(ErrorCategory::Domain, code, message)
    }

    /// Reports failure to resolve the requested target.
    pub fn selection(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(ErrorCategory::Selection, code, message)
    }

    /// Adds one diagnostic value by name.
    #[must_use]
    pub fn detail(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.details.insert(key.to_owned(), value.into());
        self
    }

    /// Supplies a suggested recovery step.
    #[must_use]
    pub fn next_action(mut self, action: impl Into<String>) -> Self {
        self.recommended_next_action = Some(action.into());
        self
    }

    /// Sets the guidance for repeating this call.
    #[must_use]
    pub fn retry(mut self, posture: RetryPosture) -> Self {
        self.retry_posture = posture;
        self
    }
}
