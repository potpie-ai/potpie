use std::fmt::Write as _;
use std::ops::Range;

use crate::staging::{Citation, StagedDocument};
use crate::{Format, ParseError, TARGET_CHARS};

#[cfg(feature = "documents")]
use crate::source_spans::{SourceLocation, SourceRange};
#[cfg(feature = "documents")]
use calamine::{Data, DataRef, ExcelDateTime};
#[cfg(feature = "documents")]
use std::borrow::Cow;
#[cfg(feature = "documents")]
use std::collections::{hash_map::Entry, HashMap};

pub(crate) fn stage_delimited(
    text: &str,
    format: Format,
    output: &mut StagedDocument,
) -> Result<(), ParseError> {
    let (delimiter, label) = if format == Format::Tsv {
        (b'\t', "TSV")
    } else {
        (b',', "CSV")
    };
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .delimiter(delimiter)
        .from_reader(text.as_bytes());
    let mut stager = Rows::new(output, format.name(), label, true);
    let mut record = csv::StringRecord::new();
    let mut row = String::new();
    while reader
        .read_record(&mut record)
        .map_err(|_| ParseError::Malformed)?
    {
        let position = record.position().ok_or(ParseError::Malformed)?;
        let skipped = &text.as_bytes()[position.byte() as usize..];
        // The CSV reader accepts EOF inside a quoted field. Check the last
        // record before that permissive behavior can absorb later source rows.
        if reader.position().byte() == text.len() as u64 && unterminated_quote(skipped, delimiter) {
            return Err(ParseError::Malformed);
        }
        row.clear();
        for (column, value) in record.iter().enumerate() {
            if !value.trim().is_empty() {
                append_cell(&mut row, column as u32, value)?;
            }
        }
        if row.is_empty() {
            continue;
        }
        let mut line = position.line();
        for (index, byte) in skipped.iter().enumerate() {
            match byte {
                b'\n' => line += 1,
                b'\r' if skipped.get(index + 1) != Some(&b'\n') => line += 1,
                b'\r' => {}
                _ => break,
            }
        }
        stager.add(line, &row)?;
    }
    stager.flush()
}

fn unterminated_quote(bytes: &[u8], delimiter: u8) -> bool {
    #[derive(Clone, Copy)]
    enum Field {
        Start,
        Unquoted,
        Quoted,
        AfterQuote,
    }

    let mut state = Field::Start;
    for &byte in bytes {
        state = match (state, byte) {
            (Field::Start | Field::AfterQuote, b'"') => Field::Quoted,
            (Field::Quoted, b'"') => Field::AfterQuote,
            (Field::Quoted, _) => Field::Quoted,
            (_, b'\n' | b'\r') => Field::Start,
            (_, byte) if byte == delimiter => Field::Start,
            _ => Field::Unquoted,
        };
    }
    matches!(state, Field::Quoted)
}

pub(crate) fn stage_jsonl(text: &str, output: &mut StagedDocument) -> Result<(), ParseError> {
    let mut stager = Rows::new(output, "jsonl", "JSONL", false);
    for (index, line) in text.lines().enumerate() {
        let line = line.trim_matches([' ', '\t', '\r']);
        if line.is_empty() {
            continue;
        }
        // Validate one value per line without allocating a second JSON tree.
        serde_json::from_str::<serde::de::IgnoredAny>(line).map_err(|_| ParseError::Malformed)?;
        stager.add(index as u64 + 1, line)?;
    }
    stager.flush()
}

#[cfg(feature = "documents")]
pub(crate) fn stage_xlsx(bytes: &[u8], output: &mut StagedDocument) -> Result<(), ParseError> {
    use calamine::{Reader, SheetType, Xlsx};
    use std::io::Cursor;

    let mut workbook = Xlsx::new(Cursor::new(bytes)).map_err(|_| ParseError::Malformed)?;
    let date_limit = if workbook.has_1904_epoch() {
        2_957_004.0
    } else {
        2_958_466.0
    };
    let sheets = workbook.sheets_metadata().to_vec();
    for (index, sheet) in sheets.into_iter().enumerate() {
        if matches!(sheet.typ, SheetType::ChartSheet | SheetType::DialogSheet) {
            continue;
        }
        let mut cells = workbook
            .worksheet_cells_reader(&sheet.name)
            .map_err(|_| ParseError::Malformed)?;
        let time_only_styles: Vec<_> = cells
            .styles()
            .iter()
            .map(|style| {
                style
                    .number_format
                    .as_ref()
                    .is_some_and(|format| is_time_only_format(&format.format_code))
            })
            .collect();
        let prefix = format!("sheet-{}", index + 1);
        let mut stager = Rows::new(output, &prefix, &sheet.name, true);
        let mut row_text = String::new();
        let mut row_ranges = HashMap::new();
        let mut row_number = 0;
        let mut has_empty_cells = false;
        while let Some((cell, style_id)) = cells
            .next_cell_with_style_id()
            .map_err(|_| ParseError::Malformed)?
        {
            has_empty_cells |= matches!(cell.get_value(), DataRef::Empty);
            let time_only = time_only_styles.get(style_id).copied().unwrap_or(false);
            let value = render_xlsx_cell(cell.get_value(), date_limit, time_only);
            if value.trim().is_empty() {
                continue;
            }
            let (row, column) = cell.get_position();
            let next_row = u64::from(row) + 1;
            if next_row != row_number {
                if next_row <= row_number {
                    return Err(ParseError::Malformed);
                }
                if !row_text.is_empty() {
                    stager.add_cells(row_number, &row_text, &mut row_ranges)?;
                    row_text.clear();
                }
                row_number = next_row;
            }
            let bytes = append_cell(&mut row_text, column, &value)?;
            let remaining = stager.output.remaining_source_spans();
            if remaining > 0 {
                let can_capture = remaining > stager.ranges.len() + row_ranges.len();
                match row_ranges.entry(column) {
                    Entry::Occupied(mut range) => {
                        // A duplicate address can't identify either value precisely.
                        *range.get_mut() = None;
                    }
                    Entry::Vacant(range) if can_capture => {
                        range.insert(Some(SourceRange {
                            bytes,
                            location: SourceLocation::Cell {
                                sheet: sheet.name.clone(),
                                row: next_row,
                                column: u64::from(column) + 1,
                            },
                        }));
                    }
                    Entry::Vacant(_) => {}
                }
            }
        }
        drop(cells);
        if has_empty_cells {
            // Calamine exposes formula metadata and style IDs through separate
            // streams. Only rescan sheets where a cached result could be missing.
            let mut formulas = workbook
                .worksheet_cells_reader(&sheet.name)
                .map_err(|_| ParseError::Malformed)?;
            while let Some(cell) = formulas
                .next_cell_with_formula_metadata()
                .map_err(|_| ParseError::Malformed)?
            {
                if cell.formula.is_some() && matches!(cell.value, DataRef::Empty) {
                    let (row, column) = cell.pos;
                    let mut address = String::new();
                    append_column_label(&mut address, column);
                    write!(address, "{}", u64::from(row) + 1)
                        .expect("writing to a string cannot fail");
                    return Err(ParseError::MissingFormulaCache {
                        sheet: sheet.name,
                        cell: address,
                    });
                }
            }
        }
        if !row_text.is_empty() {
            stager.add_cells(row_number, &row_text, &mut row_ranges)?;
        }
        stager.flush()?;
    }
    Ok(())
}

#[cfg(feature = "documents")]
fn render_xlsx_cell<'a>(value: &'a DataRef<'_>, date_limit: f64, time_only: bool) -> Cow<'a, str> {
    match value {
        DataRef::Empty => Cow::Borrowed(""),
        DataRef::String(text) | DataRef::DateTimeIso(text) | DataRef::DurationIso(text) => {
            Cow::Borrowed(text)
        }
        DataRef::SharedString(text) => Cow::Borrowed(text),
        DataRef::DateTime(value) => {
            Cow::Owned(render_excel_date_time(*value, date_limit, time_only))
        }
        other => Cow::Owned(Data::from(other.clone()).to_string()),
    }
}

#[cfg(feature = "documents")]
fn is_time_only_format(format: &str) -> bool {
    // Inspect the first number-format section, matching Calamine's type detection.
    // A short m token is minutes only after hours or before seconds.
    let mut code = format.as_bytes();
    let mut tokens = Vec::new();
    let mut has_clock = false;
    while let Some((&byte, rest)) = code.split_first() {
        code = rest;
        match byte.to_ascii_lowercase() {
            b';' => break,
            b'\\' | b'_' | b'*' => code = rest.get(1..).unwrap_or_default(),
            b'[' | b'"' => {
                let end = if byte == b'[' { b']' } else { b'"' };
                let Some(offset) = rest.iter().position(|&value| value == end) else {
                    return false;
                };
                code = &rest[offset + 1..];
            }
            b'a' if rest
                .get(..4)
                .is_some_and(|part| part.eq_ignore_ascii_case(b"m/pm")) =>
            {
                has_clock = true;
                code = &rest[4..];
            }
            b'a' if rest
                .get(..2)
                .is_some_and(|part| part.eq_ignore_ascii_case(b"/p")) =>
            {
                has_clock = true;
                code = &rest[2..];
            }
            b'd' | b'y' | b'e' | b'g' => return false,
            token @ (b'h' | b'm' | b's') => {
                let run = rest
                    .iter()
                    .take_while(|value| value.to_ascii_lowercase() == token)
                    .count();
                if token == b'm' && run >= 2 {
                    return false;
                }
                has_clock |= token != b'm';
                tokens.push(token);
                code = &rest[run..];
            }
            _ => {}
        }
    }
    has_clock
        && tokens.iter().enumerate().all(|(index, &token)| {
            token != b'm'
                || (index > 0 && tokens[index - 1] == b'h')
                || tokens.get(index + 1) == Some(&b's')
        })
}

#[cfg(feature = "documents")]
fn render_excel_date_time(value: ExcelDateTime, date_limit: f64, time_only: bool) -> String {
    let serial = value.as_f64();
    if value.is_duration() {
        let millis = (serial * 86_400_000.0).round();
        if millis.abs() < i64::MAX as f64 {
            let millis = millis as i64;
            let magnitude = millis.unsigned_abs();
            let seconds = magnitude / 1_000;
            let sign = if millis < 0 { "-" } else { "" };
            let clock = render_clock(
                seconds / 3_600,
                seconds / 60 % 60,
                seconds % 60,
                magnitude % 1_000,
            );
            return format!("{sign}{clock}");
        }
    } else if (0.0..date_limit).contains(&serial) {
        let (year, month, day, hour, minute, second, milli) = value.to_ymd_hms_milli();
        let clock = render_clock(hour.into(), minute.into(), second.into(), milli.into());
        if time_only {
            return clock;
        }
        let date = format!("{year:04}-{month:02}-{day:02}");
        if (hour, minute, second, milli) == (0, 0, 0, 0) {
            return date;
        }
        return format!("{date} {clock}");
    }
    // Keep out-of-range numbers instead of letting the date conversion clamp them.
    value.to_string()
}

#[cfg(feature = "documents")]
fn render_clock(hour: u64, minute: u64, second: u64, milli: u64) -> String {
    let clock = format!("{hour:02}:{minute:02}:{second:02}");
    if milli == 0 {
        clock
    } else {
        format!("{clock}.{milli:03}")
    }
}

fn append_column_label(out: &mut String, mut column: u32) {
    // Use A, B, AA identifiers so empty columns need no placeholder cells.
    // Seven base-26 letters suffice for every u32 column index.
    let mut letters = [' '; 7];
    let mut start = letters.len();
    loop {
        start -= 1;
        letters[start] = char::from(b'A' + (column % 26) as u8);
        if column < 26 {
            break;
        }
        column = column / 26 - 1;
    }
    out.extend(letters[start..].iter().copied());
}

fn append_cell(out: &mut String, column: u32, value: &str) -> Result<Range<usize>, ParseError> {
    if !out.is_empty() {
        out.push_str(" | ");
    }
    append_column_label(out, column);
    out.push('=');
    let value_start = out.len();
    // Keep the original row address on continuations, even for multiline cells.
    for word in value.split_whitespace() {
        out.push_str(word);
        out.push(' ');
    }
    if out.len() > 64 * 1024 * 1024 {
        return Err(ParseError::LimitExceeded("64 MiB rendered spreadsheet row"));
    }
    Ok(value_start..out.len().saturating_sub(1))
}

struct Rows<'a> {
    output: &'a mut StagedDocument,
    prefix: &'a str,
    name: &'a str,
    first: u64,
    last: u64,
    text: String,
    chars: usize,
    repeat_header: bool,
    header: String,
    header_chars: usize,
    #[cfg(feature = "documents")]
    ranges: Vec<SourceRange>,
}

impl<'a> Rows<'a> {
    fn new(
        output: &'a mut StagedDocument,
        prefix: &'a str,
        name: &'a str,
        repeat_header: bool,
    ) -> Self {
        Self {
            output,
            prefix,
            name,
            first: 0,
            last: 0,
            text: String::new(),
            chars: 0,
            repeat_header,
            header: String::new(),
            header_chars: 0,
            #[cfg(feature = "documents")]
            ranges: Vec::new(),
        }
    }

    fn add(&mut self, row: u64, text: &str) -> Result<(), ParseError> {
        self.add_line(row, text).map(|_| ())
    }

    #[cfg(feature = "documents")]
    fn add_cells(
        &mut self,
        row: u64,
        text: &str,
        ranges: &mut HashMap<u32, Option<SourceRange>>,
    ) -> Result<(), ParseError> {
        let offset = self.add_line(row, text)?;
        let first = self.ranges.len();
        self.ranges.extend(
            ranges
                .drain()
                .filter_map(|(_, range)| range)
                .map(|mut range| {
                    range.bytes = (offset + range.bytes.start)..(offset + range.bytes.end);
                    range
                }),
        );
        self.ranges[first..].sort_unstable_by_key(|range| range.bytes.start);
        Ok(())
    }

    fn add_line(&mut self, row: u64, text: &str) -> Result<usize, ParseError> {
        let text = text.trim_end();
        // The row number is one-based. Count its digits and the framing
        // without allocating a separate string for every rendered row.
        let chars = "Row  · \n".chars().count() + row.ilog10() as usize + 1 + text.chars().count();
        if self.last > 0 && self.chars + chars > TARGET_CHARS {
            self.flush()?;
        }
        if self.first == 0 {
            self.first = row;
            if self.last > 0 && !self.header.is_empty() && chars <= TARGET_CHARS / 2 {
                self.text.push_str(&self.header);
                self.chars = self.header_chars;
            }
        }
        let line_start = self.text.len();
        write!(self.text, "Row {row} · ").expect("writing to a string cannot fail");
        let offset = self.text.len();
        self.text.push_str(text);
        self.text.push('\n');
        if self.repeat_header && self.last == 0 && chars <= TARGET_CHARS / 4 {
            self.header.push_str(&self.text[line_start..]);
            self.header_chars = chars;
        }
        self.chars += chars;
        self.last = row;
        Ok(offset)
    }

    fn flush(&mut self) -> Result<(), ParseError> {
        if self.first == 0 {
            return Ok(());
        }
        let slug = format!("{}-rows-{}", self.prefix, self.first);
        let label = if self.first == self.last {
            format!("{} · row {}", self.name, self.first)
        } else {
            format!("{} · rows {}–{}", self.name, self.first, self.last)
        };
        #[cfg(feature = "documents")]
        if !self.ranges.is_empty() {
            self.output
                .add_section_with_ranges(&slug, &label, &self.text, &self.ranges)?;
            self.ranges.clear();
            self.reset();
            return Ok(());
        }
        self.output
            .add_section(&slug, &label, &self.text, Citation::Section, &[])?;
        self.reset();
        Ok(())
    }

    fn reset(&mut self) {
        self.first = 0;
        self.text.clear();
        self.chars = 0;
    }
}
