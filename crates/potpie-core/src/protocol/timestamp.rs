//! ISO 8601 timestamps, read and written as the reference does.

use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::de::{Deserializer, Error, Visitor};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::{json, Value};

use crate::protocol::wire::{SchemaTypes, WireType};

const DAY: i64 = 86_400;
const MICROS: i64 = 1_000_000;

/// A date and time with an optional UTC offset.
///
/// Two timestamps are equal when they are written the same way. Compare
/// [`Timestamp::utc_micros`] to order moments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Timestamp {
    /// Microseconds since 1970-01-01 00:00 on the clock that was written.
    local_micros: i64,
    offset_seconds: Option<i32>,
}

impl Timestamp {
    pub fn now() -> Self {
        let elapsed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        Self {
            local_micros: elapsed.as_micros() as i64,
            offset_seconds: Some(0),
        }
    }

    /// The moment in microseconds since the epoch, for a year from 1 to 9999.
    pub fn from_utc_micros(micros: i64) -> Option<Self> {
        let (first, end) = (days_from_civil(1, 1, 1), days_from_civil(10_000, 1, 1));
        (first * DAY * MICROS..end * DAY * MICROS)
            .contains(&micros)
            .then_some(Self {
                local_micros: micros,
                offset_seconds: Some(0),
            })
    }

    /// Microseconds since the epoch. A timestamp without an offset is UTC.
    pub fn utc_micros(self) -> i64 {
        self.local_micros - i64::from(self.offset_seconds.unwrap_or(0)) * MICROS
    }

    /// Reads a calendar date with an optional time and offset, in the extended
    /// or the basic format. Digits after the sixth decimal are dropped.
    pub fn parse(text: &str) -> Option<Self> {
        let mut input = Digits(text.as_bytes());
        let year = input.number(4)?;
        let dashed = input.eat(b'-');
        let month = input.number(2)?;
        if dashed && !input.eat(b'-') {
            return None;
        }
        let day = input.number(2)?;
        if year == 0 || !(1..=12).contains(&month) || !(1..=days_in(year, month)).contains(&day) {
            return None;
        }
        let midnight = days_from_civil(year, month, day) * DAY * MICROS;
        if input.0.is_empty() {
            return Some(Self {
                local_micros: midnight,
                offset_seconds: None,
            });
        }
        // Any one character may stand between the date and the time.
        let separator = std::str::from_utf8(input.0).ok()?.chars().next()?;
        input.0 = &input.0[separator.len_utf8()..];

        let (hour, minute, second) = input.clock()?;
        if hour > 23 {
            return None;
        }
        let mut micros = 0;
        if second.is_some() && (input.eat(b'.') || input.eat(b',')) {
            let digits = input
                .0
                .iter()
                .take_while(|byte| byte.is_ascii_digit())
                .count();
            if digits == 0 {
                return None;
            }
            for place in 0..6 {
                let digit = input.0[..digits].get(place).map_or(0, |digit| digit - b'0');
                micros = micros * 10 + i64::from(digit);
            }
            input.0 = &input.0[digits..];
        }
        if input.0.len() > 1 {
            input.eat(b' ');
        }
        let offset_seconds = input.offset()?;
        let seconds = hour * 3600 + minute * 60 + second.unwrap_or(0);
        Some(Self {
            local_micros: midnight + seconds * MICROS + micros,
            offset_seconds,
        })
    }
}

struct Digits<'a>(&'a [u8]);

impl Digits<'_> {
    fn eat(&mut self, wanted: u8) -> bool {
        let found = self.0.first() == Some(&wanted);
        if found {
            self.0 = &self.0[1..];
        }
        found
    }

    fn number(&mut self, width: usize) -> Option<i64> {
        let digits = self.0.get(..width)?;
        let mut value = 0;
        for digit in digits {
            if !digit.is_ascii_digit() {
                return None;
            }
            value = value * 10 + i64::from(digit - b'0');
        }
        self.0 = &self.0[width..];
        Some(value)
    }

    /// `HH[:MM[:SS]]` or `HH[MM[SS]]`.
    fn clock(&mut self) -> Option<(i64, i64, Option<i64>)> {
        let hour = self.number(2)?;
        let colons = self.eat(b':');
        if !colons && !self.0.first().is_some_and(u8::is_ascii_digit) {
            return Some((hour, 0, None));
        }
        let minute = self.number(2)?;
        let more = if colons {
            self.eat(b':')
        } else {
            self.0.first().is_some_and(u8::is_ascii_digit)
        };
        let second = if more { Some(self.number(2)?) } else { None };
        (minute < 60 && second.unwrap_or(0) < 60).then_some((hour, minute, second))
    }

    /// The rest of the text: nothing, `Z`, or a signed offset under 24 hours.
    fn offset(&mut self) -> Option<Option<i32>> {
        let sign = match self.0 {
            [] => return Some(None),
            [b'Z'] => return Some(Some(0)),
            [b'+', ..] => 1,
            [b'-', ..] => -1,
            _ => return None,
        };
        self.0 = &self.0[1..];
        let (hour, minute, second) = self.clock()?;
        let seconds = hour * 3600 + minute * 60 + second.unwrap_or(0);
        (self.0.is_empty() && seconds < DAY).then_some(Some(sign * seconds as i32))
    }
}

const fn is_leap(year: i64) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

const fn days_in(year: i64, month: i64) -> i64 {
    match month {
        2 if is_leap(year) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// Days since 1970-01-01 in the Gregorian calendar.
const fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    // Counts from 0000-03-01, so the leap day ends each 400-year era.
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let year_of_era = year.rem_euclid(400);
    let day_of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    era * 146_097 + year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year - 719_468
}

/// The inverse of [`days_from_civil`].
const fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let days = days + 719_468;
    let era = days.div_euclid(146_097);
    let day_of_era = days.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted + 2) / 5 + 1;
    let month = if shifted < 10 {
        shifted + 3
    } else {
        shifted - 9
    };
    let year = era * 400 + year_of_era + if month <= 2 { 1 } else { 0 };
    (year, month, day)
}

impl fmt::Display for Timestamp {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let seconds = self.local_micros.div_euclid(MICROS);
        let micros = self.local_micros.rem_euclid(MICROS);
        let (year, month, day) = civil_from_days(seconds.div_euclid(DAY));
        let time = seconds.rem_euclid(DAY);
        write!(
            formatter,
            "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}",
            time / 3600,
            time / 60 % 60,
            time % 60
        )?;
        if micros != 0 {
            write!(formatter, ".{micros:06}")?;
        }
        if let Some(offset) = self.offset_seconds {
            let sign = if offset < 0 { '-' } else { '+' };
            let offset = offset.abs();
            write!(
                formatter,
                "{sign}{:02}:{:02}",
                offset / 3600,
                offset / 60 % 60
            )?;
            if offset % 60 != 0 {
                write!(formatter, ":{:02}", offset % 60)?;
            }
        }
        Ok(())
    }
}

impl Serialize for Timestamp {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for Timestamp {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TimestampVisitor;
        impl Visitor<'_> for TimestampVisitor {
            type Value = Timestamp;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an ISO 8601 date and time")
            }
            fn visit_str<E: Error>(self, text: &str) -> Result<Self::Value, E> {
                Timestamp::parse(text)
                    .ok_or_else(|| E::invalid_value(serde::de::Unexpected::Str(text), &self))
            }
        }
        deserializer.deserialize_str(TimestampVisitor)
    }
}

impl WireType for Timestamp {
    fn schema(_types: &mut SchemaTypes) -> Value {
        json!({"kind": "datetime"})
    }
}

/// All offset spellings, plus one byte beyond the longest valid suffix.
#[cfg(kani)]
#[kani::proof]
#[kani::unwind(4)]
fn offsets_accept_exactly_the_wire_grammar() {
    fn pair(a: u8, b: u8) -> Option<i32> {
        if !a.is_ascii_digit() || !b.is_ascii_digit() {
            return None;
        }
        Some(10 * i32::from(a - b'0') + i32::from(b - b'0'))
    }
    fn signed(bytes: &[u8]) -> Option<i32> {
        let (&sign, body) = bytes.split_first()?;
        let (hours, minutes, seconds) = match *body {
            [a, b] => (pair(a, b)?, 0, 0),
            [a, b, c, d] | [a, b, b':', c, d] => (pair(a, b)?, pair(c, d)?, 0),
            [a, b, c, d, e, f] | [a, b, b':', c, d, b':', e, f] => {
                (pair(a, b)?, pair(c, d)?, pair(e, f)?)
            }
            _ => return None,
        };
        if hours >= 24 || minutes >= 60 || seconds >= 60 {
            return None;
        }
        let value = (hours * 60 + minutes) * 60 + seconds;
        match sign {
            b'+' => Some(value),
            b'-' => Some(-value),
            _ => None,
        }
    }
    let bytes: [u8; 10] = kani::any();
    let len: usize = kani::any();
    kani::assume(len <= bytes.len());
    let suffix = &bytes[..len];
    let expected = match suffix {
        [] => Some(None),
        [b'Z'] => Some(Some(0)),
        _ => signed(suffix).map(Some),
    };
    assert!(Digits(suffix).offset() == expected);
    kani::cover!(len == 9 && expected == Some(Some(-86399)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::claims::UtcMicros;
    use proptest::prelude::*;

    // The common four-digit calendar of claim timestamps and the wire codec.
    const FIRST: i64 = -62_135_596_800_000_000;
    const LAST: i64 = 253_402_300_799_999_999;

    #[test]
    fn utc_range_includes_the_first_and_last_microseconds() {
        assert!(Timestamp::from_utc_micros(FIRST - 1).is_none());
        assert!(Timestamp::from_utc_micros(LAST + 1).is_none());
        for micros in [FIRST, -1, 0, 1, LAST] {
            let text = UtcMicros(micros).to_iso8601();
            assert_eq!(
                Timestamp::parse(&text).unwrap(),
                Timestamp::from_utc_micros(micros).unwrap()
            );
        }
    }

    proptest! {
        #[test]
        fn wire_and_claim_clocks_agree_across_offsets(
            local in FIRST..=LAST, minutes in -1439i32..=1439,
        ) {
            let stamp = Timestamp { local_micros: local, offset_seconds: Some(minutes * 60) };
            let text = stamp.to_string();
            let expected = local - i64::from(minutes) * 60 * MICROS;
            prop_assert_eq!(Timestamp::parse(&text), Some(stamp));
            prop_assert_eq!(stamp.utc_micros(), expected);
            prop_assert_eq!(UtcMicros::parse_iso8601(&text), Ok(UtcMicros(expected)));
            let canonical = UtcMicros(local).to_iso8601();
            prop_assert_eq!(Timestamp::parse(&canonical), Timestamp::from_utc_micros(local));
            prop_assert_eq!(UtcMicros::parse_iso8601(&canonical), Ok(UtcMicros(local)));
        }
    }

    /// Walks the calendar by hand, so it checks every date there is.
    #[test]
    fn every_date_from_year_1_to_9999_has_its_own_day() {
        let mut count = days_from_civil(1, 1, 1);
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        for year in 1..=9999 {
            for month in 1..=12 {
                for day in 1..=days_in(year, month) {
                    assert_eq!(days_from_civil(year, month, day), count);
                    assert_eq!(civil_from_days(count), (year, month, day));
                    let midnight = UtcMicros(count * DAY * MICROS);
                    let text = format!("{year:04}-{month:02}-{day:02}T00:00:00+00:00");
                    assert_eq!(midnight.to_iso8601(), text);
                    assert_eq!(UtcMicros::parse_iso8601(&text), Ok(midnight));
                    count += 1;
                }
            }
        }
        assert_eq!(count, days_from_civil(10_000, 1, 1));
    }
}
