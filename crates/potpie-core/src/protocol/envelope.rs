//! Requests and responses as they cross a transport.
//!
//! A request body is read in two passes over borrowed text: one finds the
//! envelope's fields, and one decodes the payload straight into its type.

use std::fmt;

use serde::de::{DeserializeOwned, Deserializer, IgnoredAny, MapAccess, Visitor};
use serde::ser::{SerializeMap, SerializeStruct, Serializer};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use serde_json::Value;

use crate::protocol::catalog::{Control, Operation, OperationResult, Payload, Served};
use crate::protocol::decode::{has_wide_integer, PayloadError};
use crate::protocol::error::{present, BoundaryError};
use crate::protocol::policy::ProtocolRange;
use crate::protocol::wire::{literals, JsonMap, Key};
use crate::protocol::{CATALOG_FINGERPRINT, PROTOCOL_RANGE, PROTOCOL_VERSION};

/// Which pot an operation is for.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Selector {
    /// A pot by ID or name.
    Explicit(String),
    /// The caller's active pot.
    Active,
    /// The default pot of a repository.
    Repository(String),
}

impl Serialize for Selector {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let (kind, value) = match self {
            Self::Explicit(value) => ("explicit", Some(value)),
            Self::Active => ("active", None),
            Self::Repository(value) => ("repository", Some(value)),
        };
        let mut selector = serializer.serialize_struct("Selector", 2)?;
        selector.serialize_field("kind", kind)?;
        selector.serialize_field("value", &value)?;
        selector.end()
    }
}

/// The caller's consent to one destructive request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DestructiveIntent {
    /// Whether the caller explicitly approved the action.
    pub confirmed: bool,
    /// Exact operation the caller approved.
    pub operation: String,
    /// Target covered by the approval.
    pub selector: Selector,
    /// Request to which the approval applies.
    pub request_id: String,
}

/// What an operation request asks for.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)] // One per request, like `Payload`.
pub enum Call {
    /// Typed request from the shared operation catalog.
    Catalog(Payload),
    /// An operation that the host registered. The host decodes its payload.
    Extension {
        /// Extension name supplied by the host.
        name: String,
        /// Arguments for the extension.
        payload: JsonMap,
    },
}

impl Call {
    /// Returns the operation name for either kind of call.
    pub fn name(&self) -> &str {
        match self {
            Self::Catalog(payload) => payload.operation().as_str(),
            Self::Extension { name, .. } => name,
        }
    }
}

/// Operation and the context needed to authorize it.
#[derive(Debug, Clone, PartialEq)]
pub struct OperationRequest {
    /// How the host should choose the target.
    pub selector: Selector,
    /// Operation and its arguments.
    pub call: Call,
    /// Explicit confirmation bound to this request, when required.
    pub destructive_intent: Option<DestructiveIntent>,
    /// Token from a compatible handshake, when supplied.
    pub compatibility_ticket: Option<String>,
}

/// Compatibility information sent before a daemon call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HandshakePayload {
    /// Lowest protocol version the client accepts.
    pub client_protocol_min: i64,
    /// Highest protocol version the client accepts.
    pub client_protocol_max: i64,
    /// Boot ID from discovery, if known.
    #[serde(deserialize_with = "present")]
    pub expected_instance_id: Option<String>,
    /// Digest of the client's operation definitions.
    pub client_operation_catalog_fingerprint: String,
}

impl HandshakePayload {
    /// The versions the client speaks. A decoded payload always has a range.
    pub const fn range(&self) -> Option<ProtocolRange> {
        ProtocolRange::new(self.client_protocol_min, self.client_protocol_max)
    }
}

impl Default for HandshakePayload {
    fn default() -> Self {
        Self {
            client_protocol_min: PROTOCOL_RANGE.min(),
            client_protocol_max: PROTOCOL_RANGE.max(),
            expected_instance_id: None,
            client_operation_catalog_fingerprint: CATALOG_FINGERPRINT.to_owned(),
        }
    }
}

/// One application call or daemon control message.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)] // One per request, like `Payload`.
pub enum RequestBody {
    /// Run a selected operation.
    Operation(OperationRequest),
    /// Negotiate protocol and catalog compatibility.
    Handshake(HandshakePayload),
    /// Inspect the running daemon.
    Status {
        /// Handshake token for this status request.
        compatibility_ticket: Option<String>,
    },
    /// Ask the daemon to stop.
    Shutdown {
        /// Caller explanation for stopping.
        reason: String,
        /// Handshake token for this shutdown request.
        compatibility_ticket: Option<String>,
    },
}

/// Versioned message sent to an endpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    /// Wire version used by this request.
    pub protocol_version: i64,
    /// Correlation ID the response must echo.
    pub request_id: String,
    /// Control message or application arguments.
    pub body: RequestBody,
}

impl Request {
    /// A request in the version this crate writes.
    pub fn new(request_id: impl Into<String>, body: RequestBody) -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION,
            request_id: request_id.into(),
            body,
        }
    }

    /// Returns the wire name used for dispatch.
    pub fn operation(&self) -> &str {
        match &self.body {
            RequestBody::Operation(request) => request.call.name(),
            RequestBody::Handshake(_) => Control::Handshake.as_str(),
            RequestBody::Status { .. } => Control::Status.as_str(),
            RequestBody::Shutdown { .. } => Control::Shutdown.as_str(),
        }
    }
}

/// Writes the canonical request: defaults left out, keys in a fixed order.
impl Serialize for Request {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut document = serializer.serialize_map(None)?;
        document.serialize_entry("protocol_version", &self.protocol_version)?;
        document.serialize_entry("request_id", &self.request_id)?;
        document.serialize_entry("operation", self.operation())?;
        match &self.body {
            RequestBody::Operation(request) => {
                document.serialize_entry("selector", &request.selector)?;
                match &request.call {
                    Call::Catalog(payload) => document.serialize_entry("payload", payload)?,
                    Call::Extension { payload, .. } => {
                        document.serialize_entry("payload", payload)?;
                    }
                }
                document.serialize_entry("destructive_intent", &request.destructive_intent)?;
                document.serialize_entry("compatibility_ticket", &request.compatibility_ticket)?;
            }
            RequestBody::Handshake(payload) => document.serialize_entry("payload", payload)?,
            RequestBody::Status {
                compatibility_ticket,
            } => {
                document.serialize_entry("payload", &JsonMap::new())?;
                document.serialize_entry("compatibility_ticket", compatibility_ticket)?;
            }
            RequestBody::Shutdown {
                reason,
                compatibility_ticket,
            } => {
                document.serialize_entry("payload", &serde_json::json!({"reason": reason}))?;
                document.serialize_entry("compatibility_ticket", compatibility_ticket)?;
            }
        }
        document.end()
    }
}

/// The fields of a JSON object, borrowed from its text.
///
/// `NAMES` are the declared fields. The last of two equal keys wins.
struct Fields<'a, const N: usize> {
    values: [Option<&'a str>; N],
    undeclared: bool,
}

impl<'a, const N: usize> Fields<'a, N> {
    fn read(json: &'a [u8], names: &[&str; N]) -> Option<Self> {
        struct FieldsVisitor<'n, const N: usize>(&'n [&'n str; N]);
        impl<'de, const N: usize> Visitor<'de> for FieldsVisitor<'_, N> {
            type Value = Fields<'de, N>;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut fields = Fields {
                    values: [None; N],
                    undeclared: false,
                };
                while let Some(key) = map.next_key::<Key<'de>>()? {
                    match self.0.iter().position(|name| *name == key.as_str()) {
                        Some(index) => {
                            fields.values[index] = Some(map.next_value::<&RawValue>()?.get());
                        }
                        None => {
                            map.next_value::<IgnoredAny>()?;
                            fields.undeclared = true;
                        }
                    }
                }
                Ok(fields)
            }
        }
        let mut deserializer = serde_json::Deserializer::from_slice(json);
        let fields = deserializer.deserialize_map(FieldsVisitor(names)).ok()?;
        deserializer.end().ok()?;
        Some(fields)
    }

    /// Every field, when the object has exactly the declared ones.
    fn exact(self) -> Option<[&'a str; N]> {
        if self.undeclared || self.values.iter().any(Option::is_none) {
            return None;
        }
        Some(self.values.map(|value| value.unwrap_or("null")))
    }
}

fn parse<T: DeserializeOwned>(raw: &str) -> Option<T> {
    serde_json::from_str(raw).ok()
}

fn required_string(raw: &str) -> Option<String> {
    parse::<String>(raw).filter(|text| !text.trim().is_empty())
}

const ENVELOPE: [&str; 7] = [
    "protocol_version",
    "request_id",
    "operation",
    "payload",
    "compatibility_ticket",
    "selector",
    "destructive_intent",
];

/// The protocol version and request ID to answer a request with, each `None`
/// when the body does not have a usable one. This reads nothing else, so it is
/// safe before authentication.
pub fn request_identity(body: &[u8]) -> (Option<i64>, Option<String>) {
    let Some(fields) = Fields::read(body, &["protocol_version", "request_id"]) else {
        return (None, None);
    };
    let [version, request_id] = fields.values;
    (
        version.and_then(parse),
        request_id.and_then(required_string),
    )
}

fn malformed(message: &str) -> BoundaryError {
    BoundaryError::protocol("request_envelope_malformed", message)
}

fn payload_malformed(message: &str) -> BoundaryError {
    BoundaryError::protocol("operation_payload_malformed", message)
}

/// Decodes one request body against exactly what the host serves (PRO-1 to
/// PRO-7). Any protocol version decodes; the host refuses one it does not speak.
pub fn decode_request(body: &[u8], served: &Served) -> Result<Request, BoundaryError> {
    let fields =
        Fields::read(body, &ENVELOPE).ok_or_else(|| malformed("request must be an object"))?;
    let [version, request_id, operation, payload, ticket, selector, intent] = fields.values;
    let identity = (|| {
        Some((
            parse::<i64>(version?)?,
            required_string(request_id?)?,
            required_string(operation?)?,
        ))
    })();
    let (protocol_version, request_id, name) =
        identity.ok_or_else(|| malformed("request identity is invalid"))?;

    let operation = Operation::from_name(&name).filter(|one| served.operations.contains(*one));
    let control = Control::from_name(&name);
    let extension = served.extensions.iter().any(|one| *one == name);
    if operation.is_none() && control.is_none() && !extension {
        return Err(BoundaryError::protocol(
            "operation_unknown",
            "the requested operation is not registered",
        )
        .detail("operation", name));
    }

    let envelope_invalid = || malformed("request envelope fields are invalid");
    let payload = payload.ok_or_else(envelope_invalid)?;
    if fields.undeclared {
        return Err(envelope_invalid());
    }
    let body = if let Some(control) = control {
        let takes_ticket = control != Control::Handshake;
        if selector.is_some() || intent.is_some() || ticket.is_some() != takes_ticket {
            return Err(envelope_invalid());
        }
        decode_control(control, payload, ticket)?
    } else {
        let (Some(selector), Some(ticket)) = (selector, ticket) else {
            return Err(envelope_invalid());
        };
        let selector = decode_selector(selector)?;
        if !payload.starts_with('{') {
            return Err(payload_malformed("operation payload must be an object"));
        }
        let destructive_intent = decode_intent(intent.unwrap_or("null"))?;
        let call = match operation {
            Some(operation) => Call::Catalog(decode_payload(operation, payload)?),
            None => Call::Extension {
                payload: parse(payload)
                    .filter(|_| !has_wide_integer(payload.as_bytes()))
                    .ok_or_else(|| refuse(&name, PayloadError::Malformed))?,
                name,
            },
        };
        RequestBody::Operation(OperationRequest {
            selector,
            call,
            destructive_intent,
            compatibility_ticket: decode_ticket(ticket)?,
        })
    };
    if protocol_version < 1 {
        return Err(refuse("", PayloadError::Malformed));
    }
    Ok(Request {
        protocol_version,
        request_id,
        body,
    })
}

/// Decodes the payload of `operation` on its own (PRO-5 to PRO-7), for a caller
/// that has no envelope.
pub fn decode_payload(operation: Operation, raw: &str) -> Result<Payload, BoundaryError> {
    Payload::decode(operation, raw).map_err(|error| refuse(operation.as_str(), error))
}

fn refuse(operation: &str, error: PayloadError) -> BoundaryError {
    match error {
        PayloadError::Malformed => {
            payload_malformed("operation payload does not match the typed request")
        }
        PayloadError::Unsupported(fields) => BoundaryError::protocol(
            "request_fields_unsupported",
            format!(
                "this host does not support request fields: {}",
                fields.join(", ")
            ),
        )
        .detail("operation", operation)
        .detail("fields", fields)
        .next_action(
            "update the host to a Potpie version that supports these fields, or retry without them",
        ),
    }
}

fn decode_ticket(raw: &str) -> Result<Option<String>, BoundaryError> {
    parse(raw).ok_or_else(|| refuse("", PayloadError::Malformed))
}

fn decode_control(
    control: Control,
    payload: &str,
    ticket: Option<&str>,
) -> Result<RequestBody, BoundaryError> {
    if !payload.starts_with('{') {
        return Err(payload_malformed("control payload must be an object"));
    }
    let compatibility_ticket = decode_ticket(ticket.unwrap_or("null"))?;
    match control {
        Control::Handshake => {
            const NAMES: [&str; 4] = [
                "client_protocol_min",
                "client_protocol_max",
                "expected_instance_id",
                "client_operation_catalog_fingerprint",
            ];
            Fields::read(payload.as_bytes(), &NAMES)
                .and_then(Fields::exact)
                .ok_or_else(|| payload_malformed("handshake payload fields are invalid"))?;
            parse::<HandshakePayload>(payload)
                .filter(|one| {
                    one.range().is_some()
                        && !one.client_operation_catalog_fingerprint.trim().is_empty()
                })
                .map(RequestBody::Handshake)
                .ok_or_else(|| payload_malformed("handshake payload is invalid"))
        }
        Control::Status => {
            Fields::read(payload.as_bytes(), &[])
                .and_then(Fields::exact)
                .ok_or_else(|| payload_malformed("status payload must be empty"))?;
            Ok(RequestBody::Status {
                compatibility_ticket,
            })
        }
        Control::Shutdown => {
            let reason = Fields::read(payload.as_bytes(), &["reason"])
                .and_then(Fields::exact)
                .and_then(|[reason]| parse(reason))
                .ok_or_else(|| payload_malformed("shutdown payload is invalid"))?;
            Ok(RequestBody::Shutdown {
                reason,
                compatibility_ticket,
            })
        }
    }
}

fn decode_selector(raw: &str) -> Result<Selector, BoundaryError> {
    let refusal = |message| BoundaryError::protocol("context_selector_malformed", message);
    let [kind, value] = Fields::read(raw.as_bytes(), &["kind", "value"])
        .and_then(Fields::exact)
        .ok_or_else(|| refusal("context selector fields are invalid"))?;
    let selector = match parse::<String>(kind).as_deref() {
        Some("explicit") => required_string(value).map(Selector::Explicit),
        Some("repository") => required_string(value).map(Selector::Repository),
        Some("active") if value == "null" => Some(Selector::Active),
        _ => None,
    };
    selector.ok_or_else(|| refusal("context selector is invalid"))
}

/// Reads an intent as the caller wrote it. Whether it matches the request is
/// decided by [`crate::protocol::is_confirmed`].
fn decode_intent(raw: &str) -> Result<Option<DestructiveIntent>, BoundaryError> {
    if raw == "null" {
        return Ok(None);
    }
    let refusal = |message| BoundaryError::protocol("destructive_intent_malformed", message);
    let [confirmed, operation, selector, request_id] = Fields::read(
        raw.as_bytes(),
        &["confirmed", "operation", "selector", "request_id"],
    )
    .and_then(Fields::exact)
    .ok_or_else(|| refusal("destructive intent fields are invalid"))?;
    let selector = decode_selector(selector)?;
    let confirmed =
        parse(confirmed).ok_or_else(|| refusal("destructive confirmation is invalid"))?;
    let (Some(operation), Some(request_id)) =
        (required_string(operation), required_string(request_id))
    else {
        return Err(refusal("destructive intent is invalid"));
    };
    Ok(Some(DestructiveIntent {
        confirmed,
        operation,
        selector,
        request_id,
    }))
}

literals! {
    LifecycleState {
        Starting = "starting",
        Ready = "ready",
        Draining = "draining",
        Failed = "failed",
        Stopped = "stopped",
    }
}

/// Daemon capabilities and token for subsequent requests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HandshakeResult {
    /// Oldest supported wire version.
    pub protocol_min: i64,
    /// Newest supported wire version.
    pub protocol_max: i64,
    /// Identity of this daemon boot.
    pub instance_id: String,
    /// Admission state at handshake time.
    pub lifecycle_state: LifecycleState,
    /// The name of every operation and control the host serves, sorted.
    pub capabilities: Vec<String>,
    /// Digest of the daemon's operation definitions.
    pub operation_catalog_fingerprint: String,
    /// Token to present on later calls.
    pub compatibility_ticket: String,
}

/// Build metadata supplied by the daemon.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DaemonBuild {
    /// Source revision, when available.
    #[serde(deserialize_with = "present")]
    pub rev: Option<String>,
    /// Whether the build included local edits.
    #[serde(deserialize_with = "present")]
    pub dirty: Option<bool>,
    /// Build timestamp, when available.
    #[serde(deserialize_with = "present")]
    pub built_at: Option<String>,
}

/// Process information reported by a live daemon.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DaemonStatusResult {
    /// Identity of the responding boot.
    pub instance_id: String,
    /// Operating system process ID.
    pub pid: i64,
    /// Current admission state.
    pub lifecycle_state: LifecycleState,
    /// Storage profile in use.
    pub backend_profile: String,
    /// Address of the local explorer.
    pub ui_url: String,
    /// Absent, with `build`, from a daemon older than build reporting.
    #[serde(default)]
    pub version: Option<String>,
    /// Build details, if the daemon supplies them.
    #[serde(default)]
    pub build: Option<DaemonBuild>,
}

/// Acknowledgment of a stop request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShutdownResult {
    /// Whether shutdown was accepted, without waiting for process exit.
    pub accepted: bool,
}

/// The value of a successful response, typed by the request it answers.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
#[allow(clippy::large_enum_variant)] // One per response, like `Payload`.
pub enum ResponseValue {
    /// Application operation result.
    Operation(OperationResult),
    /// The host that registered the extension knows its type.
    Extension(Value),
    /// Negotiated capabilities and ticket.
    Handshake(HandshakeResult),
    /// Process state and build information.
    Status(DaemonStatusResult),
    /// Stop acknowledgment.
    Shutdown(ShutdownResult),
}

/// Reply matched to a particular request.
#[derive(Debug, Clone, PartialEq)]
pub struct Response {
    /// Version used to encode the reply.
    pub protocol_version: i64,
    /// Correlation ID from the request.
    pub request_id: String,
    /// Successful payload or a structured refusal.
    pub outcome: Result<ResponseValue, BoundaryError>,
}

/// The body of a successful response.
pub fn encode_success<T: Serialize>(
    protocol_version: i64,
    request_id: &str,
    value: &T,
) -> serde_json::Result<Vec<u8>> {
    #[derive(Serialize)]
    struct Outcome<'a, T> {
        ok: bool,
        value: &'a T,
    }
    encode_response(protocol_version, request_id, &Outcome { ok: true, value })
}

/// The body of a refusal.
pub fn encode_failure(protocol_version: i64, request_id: &str, error: &BoundaryError) -> Vec<u8> {
    #[derive(Serialize)]
    struct Outcome<'a> {
        ok: bool,
        error: &'a BoundaryError,
    }
    encode_response(protocol_version, request_id, &Outcome { ok: false, error })
        .expect("an error holds only strings and JSON values")
}

fn encode_response<T: Serialize>(
    protocol_version: i64,
    request_id: &str,
    outcome: &T,
) -> serde_json::Result<Vec<u8>> {
    #[derive(Serialize)]
    struct Document<'a, T> {
        protocol_version: i64,
        request_id: &'a str,
        outcome: &'a T,
    }
    serde_json::to_vec(&Document {
        protocol_version,
        request_id,
        outcome,
    })
}

/// Decodes the response to `request` (PRO-4). The error says that the body is
/// not this protocol's answer to it.
pub fn decode_response(body: &[u8], request: &Request) -> Result<Response, BoundaryError> {
    let refusal = |message| BoundaryError::protocol("response_envelope_malformed", message);
    let fields = Fields::read(body, &["protocol_version", "request_id", "outcome"])
        .ok_or_else(|| refusal("response must be an object"))?;
    let [version, request_id, outcome] = fields
        .exact()
        .ok_or_else(|| refusal("response envelope fields are invalid"))?;
    let (Some(protocol_version), Some(request_id)) =
        (parse::<i64>(version), required_string(request_id))
    else {
        return Err(refusal("response identity is invalid"));
    };
    let fields = Fields::read(outcome.as_bytes(), &["ok", "value", "error"])
        .ok_or_else(|| refusal("response outcome is invalid"))?;
    let [ok, value, error] = fields.values;
    let ok = ok
        .and_then(parse::<bool>)
        .ok_or_else(|| refusal("response outcome is invalid"))?;
    let outcome = match (ok, value, error) {
        (true, Some(value), None) if !fields.undeclared => Ok(decode_value(value, request)?),
        (false, None, Some(error)) if !fields.undeclared => {
            let error = parse::<BoundaryError>(error)
                .filter(|one| !one.code.trim().is_empty() && !one.message.trim().is_empty())
                .ok_or_else(|| {
                    BoundaryError::protocol(
                        "response_error_malformed",
                        "response error payload is invalid",
                    )
                })?;
            Err(error)
        }
        (true, ..) => return Err(refusal("success outcome fields are invalid")),
        (false, ..) => return Err(refusal("failure outcome fields are invalid")),
    };
    Ok(Response {
        protocol_version,
        request_id,
        outcome,
    })
}

fn decode_value(raw: &str, request: &Request) -> Result<ResponseValue, BoundaryError> {
    let value = match &request.body {
        RequestBody::Operation(OperationRequest {
            call: Call::Catalog(payload),
            ..
        }) => OperationResult::decode(payload.operation(), raw)
            .ok()
            .map(ResponseValue::Operation),
        RequestBody::Operation(_) => parse(raw).map(ResponseValue::Extension),
        RequestBody::Handshake(_) => parse(raw).map(ResponseValue::Handshake),
        RequestBody::Status { .. } => parse(raw).map(ResponseValue::Status),
        RequestBody::Shutdown { .. } => parse(raw).map(ResponseValue::Shutdown),
    };
    value.ok_or_else(|| {
        BoundaryError::protocol(
            "response_result_malformed",
            "operation result does not match the operation catalog",
        )
        .detail("operation", request.operation())
    })
}
