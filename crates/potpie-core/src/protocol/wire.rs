//! How a Rust type looks on the wire: its schema, its compact form, and the
//! fields of a document it does not declare.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::de::{Deserializer, Visitor};
use serde::ser::{SerializeMap, SerializeSeq, Serializer};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// A free-form JSON object. Its keys are data, not fields.
pub type JsonMap = serde_json::Map<String, Value>;

/// The `types` table of a schema document.
pub type SchemaTypes = BTreeMap<String, Value>;

pub trait WireType: Serialize + for<'de> Deserialize<'de> {
    /// Whether a value can hold JSON that no type describes.
    const FREE_FORM: bool = false;

    /// Describes this type, and adds each message it uses to `types`.
    fn schema(types: &mut SchemaTypes) -> Value;

    /// Writes this value with every field that equals its default left out.
    fn serialize_compact<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.serialize(serializer)
    }

    /// Adds the dotted path of each undeclared field in `value` to `found`.
    ///
    /// Array items share their field's path. A map's values sit under `*`.
    fn unknown_fields(_value: &Value, _prefix: &str, _found: &mut BTreeSet<String>) {}
}

/// Serializes its value in the compact form.
pub struct Compact<'a, T>(pub &'a T);

impl<T: WireType> Serialize for Compact<'_, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize_compact(serializer)
    }
}

macro_rules! scalars {
    ($($type:ty => $kind:literal),* $(,)?) => {$(
        impl WireType for $type {
            fn schema(_types: &mut SchemaTypes) -> Value {
                json!({"kind": $kind})
            }
        }
    )*};
}

scalars! {
    String => "string",
    bool => "boolean",
    i64 => "integer",
    f64 => "number",
}

impl WireType for Value {
    const FREE_FORM: bool = true;

    fn schema(_types: &mut SchemaTypes) -> Value {
        json!({"kind": "any"})
    }
}

impl WireType for JsonMap {
    const FREE_FORM: bool = true;

    fn schema(_types: &mut SchemaTypes) -> Value {
        json!({"kind": "map", "keys": {"kind": "string"}, "values": {"kind": "any"}})
    }
}

impl<T: WireType> WireType for Option<T> {
    const FREE_FORM: bool = T::FREE_FORM;

    fn schema(types: &mut SchemaTypes) -> Value {
        json!({"kind": "union", "options": [T::schema(types), {"kind": "null"}]})
    }

    fn serialize_compact<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Some(value) => value.serialize_compact(serializer),
            None => serializer.serialize_none(),
        }
    }

    fn unknown_fields(value: &Value, prefix: &str, found: &mut BTreeSet<String>) {
        T::unknown_fields(value, prefix, found);
    }
}

impl<T: WireType> WireType for Vec<T> {
    const FREE_FORM: bool = T::FREE_FORM;

    fn schema(types: &mut SchemaTypes) -> Value {
        json!({"kind": "array", "items": T::schema(types)})
    }

    fn serialize_compact<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut items = serializer.serialize_seq(Some(self.len()))?;
        for item in self {
            items.serialize_element(&Compact(item))?;
        }
        items.end()
    }

    fn unknown_fields(value: &Value, prefix: &str, found: &mut BTreeSet<String>) {
        for item in value.as_array().into_iter().flatten() {
            T::unknown_fields(item, prefix, found);
        }
    }
}

impl<T: WireType> WireType for BTreeMap<String, T> {
    const FREE_FORM: bool = T::FREE_FORM;

    fn schema(types: &mut SchemaTypes) -> Value {
        json!({"kind": "map", "keys": {"kind": "string"}, "values": T::schema(types)})
    }

    fn serialize_compact<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut entries = serializer.serialize_map(Some(self.len()))?;
        for (key, value) in self {
            entries.serialize_entry(key, &Compact(value))?;
        }
        entries.end()
    }

    fn unknown_fields(value: &Value, prefix: &str, found: &mut BTreeSet<String>) {
        for item in value.as_object().into_iter().flat_map(|map| map.values()) {
            T::unknown_fields(item, &format!("{prefix}*."), found);
        }
    }
}

/// A string with something other than white space in it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub struct NonBlank(String);

impl NonBlank {
    /// Borrows the validated text without allocating.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for NonBlank {
    type Error = &'static str;

    fn try_from(text: String) -> Result<Self, Self::Error> {
        if text.trim().is_empty() {
            Err("the text must not be blank")
        } else {
            Ok(Self(text))
        }
    }
}

impl WireType for NonBlank {
    fn schema(types: &mut SchemaTypes) -> Value {
        String::schema(types)
    }
}

/// The default of an empty string, array or object.
pub(crate) fn empty<T: Default>() -> T {
    T::default()
}

/// A field's wire name: the Rust name without the raw identifier prefix.
pub(crate) const fn field_name(name: &'static str) -> &'static str {
    match name.as_bytes() {
        [b'r', b'#', ..] => name.split_at(2).1,
        _ => name,
    }
}

/// An object key, borrowed from the document unless it has escapes.
pub(crate) enum Key<'de> {
    Borrowed(&'de str),
    Owned(String),
}

impl Key<'_> {
    #[inline]
    pub(crate) fn as_str(&self) -> &str {
        match self {
            Self::Borrowed(text) => text,
            Self::Owned(text) => text,
        }
    }
}

impl<'de> Deserialize<'de> for Key<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KeyVisitor;
        impl<'de> Visitor<'de> for KeyVisitor {
            type Value = Key<'de>;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a field name")
            }
            fn visit_borrowed_str<E>(self, text: &'de str) -> Result<Self::Value, E> {
                Ok(Key::Borrowed(text))
            }
            fn visit_str<E>(self, text: &str) -> Result<Self::Value, E> {
                Ok(Key::Owned(text.to_owned()))
            }
        }
        deserializer.deserialize_str(KeyVisitor)
    }
}

/// Defines messages: the struct, its decoder, its compact writer and its schema.
///
/// `field: Type;` is required. `field: Type = default;` is optional. A default
/// that is computed names its function in the schema: `= default => "name";`.
///
/// The decoder ignores an undeclared field through `IgnoredAny`, so a strict
/// caller sees it with `serde_ignored`. The last of two equal keys wins, as it
/// does in the reference.
macro_rules! messages {
    ($($python:literal {$(
        $(#[$meta:meta])*
        $name:ident {$(
            $(#[$field_meta:meta])*
            $field:ident : $type:ty $(= $default:expr $(=> $factory:literal)?)?;
        )*}
    )*})*) => {$($(
        $(#[$meta])*
        #[doc = concat!("Wire schema for `", $python, ".", stringify!($name), "`.")]
        #[derive(Debug, Clone, PartialEq, ::serde::Serialize)]
        pub struct $name {
            $(
                $(#[$field_meta])*
                #[doc = messages!(@doc $($default)?)]
                pub $field: $type,
            )*
        }

        impl<'de> ::serde::Deserialize<'de> for $name {
            fn deserialize<D: ::serde::Deserializer<'de>>(
                deserializer: D,
            ) -> Result<Self, D::Error> {
                struct MessageVisitor;
                impl<'de> ::serde::de::Visitor<'de> for MessageVisitor {
                    type Value = $name;
                    fn expecting(
                        &self,
                        formatter: &mut ::std::fmt::Formatter<'_>,
                    ) -> ::std::fmt::Result {
                        formatter.write_str(concat!("a ", stringify!($name), " object"))
                    }
                    fn visit_map<A: ::serde::de::MapAccess<'de>>(
                        self,
                        mut map: A,
                    ) -> Result<Self::Value, A::Error> {
                        $(let mut $field: Option<$type> = None;)*
                        while let Some(key) = map.next_key::<$crate::protocol::wire::Key<'de>>()? {
                            let _name = key.as_str();
                            $(if _name == const { $crate::protocol::wire::field_name(stringify!($field)) } {
                                $field = Some(map.next_value()?);
                                continue;
                            })*
                            map.next_value::<::serde::de::IgnoredAny>()?;
                        }
                        Ok($name {$(
                            $field: match $field {
                                Some(value) => value,
                                None => messages!(@missing $field $($default)?),
                            },
                        )*})
                    }
                }
                deserializer.deserialize_map(MessageVisitor)
            }
        }

        impl $crate::protocol::wire::WireType for $name {
            const FREE_FORM: bool = false $(|| <$type as $crate::protocol::wire::WireType>::FREE_FORM)*;

            fn schema(types: &mut $crate::protocol::wire::SchemaTypes) -> ::serde_json::Value {
                if !types.contains_key(stringify!($name)) {
                    // A placeholder first, so a type that uses itself ends.
                    types.insert(stringify!($name).to_owned(), ::serde_json::Value::Null);
                    let fields: Vec<::serde_json::Value> = vec![$({
                        #[allow(unused_mut)]
                        let mut field = ::serde_json::json!({
                            "name": $crate::protocol::wire::field_name(stringify!($field)),
                            "schema": <$type as $crate::protocol::wire::WireType>::schema(types),
                        });
                        messages!(@describe field $type, $($default $(=> $factory)?)?);
                        field
                    },)*];
                    types.insert(stringify!($name).to_owned(), ::serde_json::json!({
                        "kind": "object",
                        "python": concat!($python, ".", stringify!($name)),
                        "fields": fields,
                    }));
                }
                ::serde_json::json!({"kind": "ref", "name": stringify!($name)})
            }

            fn serialize_compact<S: ::serde::Serializer>(
                &self,
                serializer: S,
            ) -> Result<S::Ok, S::Error> {
                #[allow(unused_mut)]
                let mut map = serializer.serialize_map(None)?;
                $(if messages!(@sent self.$field, $type, $($default)?) {
                    ::serde::ser::SerializeMap::serialize_entry(
                        &mut map,
                        const { $crate::protocol::wire::field_name(stringify!($field)) },
                        &$crate::protocol::wire::Compact(&self.$field),
                    )?;
                })*
                ::serde::ser::SerializeMap::end(map)
            }

            fn unknown_fields(
                value: &::serde_json::Value,
                prefix: &str,
                found: &mut ::std::collections::BTreeSet<String>,
            ) {
                for (key, _item) in value.as_object().into_iter().flatten() {
                    $(if key == const { $crate::protocol::wire::field_name(stringify!($field)) } {
                        <$type as $crate::protocol::wire::WireType>::unknown_fields(
                            _item,
                            &format!("{prefix}{key}."),
                            found,
                        );
                        continue;
                    })*
                    found.insert(format!("{prefix}{key}"));
                }
            }
        }
    )*)*};

    (@doc) => { "Required on the wire, even when the value can be null." };
    (@doc $default:expr) => { concat!("If omitted, the decoder uses `", stringify!($default), "`.") };
    (@missing $field:ident) => {
        return Err(::serde::de::Error::missing_field(
            const { $crate::protocol::wire::field_name(stringify!($field)) },
        ))
    };
    (@missing $field:ident $default:expr) => { $default };

    (@describe $target:ident $type:ty,) => {
        $target["required"] = ::serde_json::Value::Bool(true);
    };
    (@describe $target:ident $type:ty, $default:expr) => {
        let default: $type = $default;
        $target["default"] = ::serde_json::json!(default);
    };
    (@describe $target:ident $type:ty, $default:expr => $factory:literal) => {
        $target["default_factory"] = ::serde_json::json!($factory);
    };

    (@sent $value:expr, $type:ty,) => { true };
    (@sent $value:expr, $type:ty, $default:expr) => {{
        let default: $type = $default;
        $value != default
    }};
}
pub(crate) use messages;

/// Gives a request whose fields are all optional its `Default`.
macro_rules! defaults {
    ($($name:ident),* $(,)?) => {$(
        impl Default for $name {
            fn default() -> Self {
                // An empty object is the definition of "every field at its default".
                <$name as ::serde::Deserialize>::deserialize(
                    ::serde::de::value::MapDeserializer::<_, ::serde::de::value::Error>::new(
                        ::std::iter::empty::<(&str, &str)>(),
                    ),
                )
                .expect("every field of a request has a default")
            }
        }
    )*};
}
pub(crate) use defaults;

/// Defines closed sets of strings.
macro_rules! literals {
    ($($(#[$meta:meta])* $name:ident { $($variant:ident = $text:literal),* $(,)? })*) => {$(
        $(#[$meta])*
        #[derive(
            Debug, Clone, Copy, PartialEq, Eq, Hash, ::serde::Serialize, ::serde::Deserialize,
        )]
        #[cfg_attr(kani, derive(kani::Arbitrary))]
        #[doc = concat!("Accepted wire strings for `", stringify!($name), "`.")]
        pub enum $name { $(
            #[doc = concat!("Serializes as `", $text, "`.")]
            #[serde(rename = $text)] $variant
        ),* }

        impl $name {
            /// Values accepted by this wire field.
            pub const ALL: &'static [Self] = &[$(Self::$variant),*];

            /// Returns the exact serialized spelling.
            pub const fn as_str(self) -> &'static str {
                match self { $(Self::$variant => $text),* }
            }
        }

        impl $crate::protocol::wire::WireType for $name {
            fn schema(_types: &mut $crate::protocol::wire::SchemaTypes) -> ::serde_json::Value {
                ::serde_json::json!({"kind": "literal", "values": [$($text),*]})
            }
        }
    )*};
}
pub(crate) use literals;
