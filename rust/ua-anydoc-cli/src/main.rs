//! Non-interactive CLI for the Rust `anydoc` document-conversion library.
//!
//! Upstream publishes its supported CLI through npm while the Rust crate is a
//! library. This wrapper keeps the official container path Rust-only and
//! preserves the documented CLI contract used by the bundled agent skill.

use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::{self, Cursor, IsTerminal, Read, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anydoc::Format;

const CONVERSION_ERROR: u8 = 1;
const USAGE_ERROR: u8 = 2;
/// Hard cap on raw input bytes read from a file or stdin: 128 MiB.
const MAX_INPUT_BYTES: u64 = 128 * 1024 * 1024;
/// Maximum entries permitted in a ZIP-based document archive (matches anydoc).
const MAX_ZIP_ENTRIES: usize = 100_000;
/// Maximum decompressed bytes permitted for a single ZIP entry: 128 MiB.
const MAX_ZIP_ENTRY_BYTES: u64 = 128 * 1024 * 1024;
/// Maximum cumulative decompressed bytes permitted across a ZIP archive: 512 MiB.
const MAX_ZIP_TOTAL_BYTES: u64 = 512 * 1024 * 1024;
const FORMATS: &str = "doc, docx, odt, pdf, ppt, pptx, rtf, epub, xlsx, ods, odp, csv";
const HELP: &str = "anydoc: convert documents to GitHub-Flavored Markdown

Usage:
  anydoc <file> [options]
  anydoc - [options] < file

Converts one document per invocation and writes the Markdown to stdout.
Pass - as the input to read the document from stdin. Never prompts; all
diagnostics go to stderr.

Options:
  -o, --output <path>    Write the Markdown to <path> instead of stdout
  -f, --format <format>  Name the input format instead of detecting it:
                         doc, docx, odt, pdf, ppt, pptx, rtf, epub,
                         xlsx, ods, odp, csv
                         (extension aliases like xls, docm, and ppsx resolve
                         to these)
  -h, --help             Print this help and exit
  -V, --version          Print the version and exit

The format is detected from the file content; the file extension is the
fallback for signature-less formats such as CSV. stdin has no extension, so
CSV input from stdin needs --format csv. Scanned or image-only PDFs need OCR,
which anydoc does not do, and error as unsupported.

Exit codes:
  0  success
  1  the document could not be read or converted
  2  usage error: unknown option, missing input, or invalid --format

Examples:
  anydoc report.docx
  anydoc slides.pptx -o slides.md
  anydoc - --format csv < data.csv
";

#[derive(Debug, PartialEq, Eq)]
struct Options {
    input: OsString,
    output: Option<PathBuf>,
    format: Option<Format>,
}

#[derive(Debug, PartialEq, Eq)]
enum ParseOutcome {
    Convert(Options),
    Help,
    Version,
}

fn main() -> ExitCode {
    let options = match parse_args(std::env::args_os().skip(1).collect()) {
        Ok(ParseOutcome::Convert(options)) => options,
        Ok(ParseOutcome::Help) => {
            print_stdout(HELP.as_bytes());
            return ExitCode::SUCCESS;
        }
        Ok(ParseOutcome::Version) => {
            print_stdout(concat!(env!("CARGO_PKG_VERSION"), "\n").as_bytes());
            return ExitCode::SUCCESS;
        }
        Err(message) => return fail(USAGE_ERROR, &message),
    };

    match convert(options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => fail(CONVERSION_ERROR, &message),
    }
}

fn parse_args(args: Vec<OsString>) -> Result<ParseOutcome, String> {
    let mut input = None;
    let mut output = None;
    let mut format = None;
    let mut positional_only = false;
    let mut index = 0;

    while index < args.len() {
        let argument = &args[index];
        let text = argument.to_string_lossy();
        if positional_only || argument == OsStr::new("-") || !text.starts_with('-') {
            if input.replace(argument.clone()).is_some() {
                return Err(format!(
                    "one document per invocation: unexpected second input '{}'",
                    argument.to_string_lossy()
                ));
            }
            index += 1;
            continue;
        }

        if argument == OsStr::new("--") {
            positional_only = true;
            index += 1;
            continue;
        }
        if matches!(text.as_ref(), "-h" | "--help") {
            return Ok(ParseOutcome::Help);
        }
        if matches!(text.as_ref(), "-V" | "--version") {
            return Ok(ParseOutcome::Version);
        }

        let (option, inline_value) = split_long_option(argument);
        match option.as_str() {
            "-o" | "--output" => {
                let value = option_value(&args, &mut index, &option, inline_value)?;
                if value.is_empty() {
                    return Err(format!("{option} requires a non-empty path"));
                }
                output = Some(PathBuf::from(value));
            }
            "-f" | "--format" => {
                let value = option_value(&args, &mut index, &option, inline_value)?;
                let value_text = value.to_string_lossy();
                format = Some(Format::from_extension(&value_text).ok_or_else(|| {
                    format!("invalid format '{value_text}'; expected one of: {FORMATS}")
                })?);
            }
            _ => return Err(format!("unknown option '{option}' (see anydoc --help)")),
        }
        index += 1;
    }

    let input = input.ok_or_else(|| {
        "missing input: pass a document path, or - for stdin (see anydoc --help)".to_string()
    })?;
    Ok(ParseOutcome::Convert(Options {
        input,
        output,
        format,
    }))
}

fn split_long_option(argument: &OsStr) -> (String, Option<OsString>) {
    let raw = argument.as_encoded_bytes();
    if raw.starts_with(b"--")
        && let Some(eq_pos) = raw.iter().position(|&b| b == b'=')
    {
        let option = String::from_utf8_lossy(&raw[..eq_pos]).into_owned();
        // SAFETY: `&raw[..eq_pos]` ends at ASCII `'='`, a valid single-byte
        // UTF-8 boundary, so the trailing slice is a valid OsStr suffix.
        let value = unsafe { OsStr::from_encoded_bytes_unchecked(&raw[eq_pos + 1..]) };
        return (option, Some(value.to_os_string()));
    }
    (argument.to_string_lossy().into_owned(), None)
}

fn option_value(
    args: &[OsString],
    index: &mut usize,
    option: &str,
    inline_value: Option<OsString>,
) -> Result<OsString, String> {
    if let Some(value) = inline_value {
        return Ok(value);
    }
    *index += 1;
    args.get(*index)
        .cloned()
        .ok_or_else(|| format!("{option} requires a value"))
}

fn read_bounded(reader: impl Read, max_bytes: u64, source: &str) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    let read = reader
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())? as u64;
    if read > max_bytes {
        return Err(format!(
            "{source} exceeds the maximum supported input size of {max_bytes} bytes"
        ));
    }
    Ok(bytes)
}

fn read_input_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|error| error.to_string())?;
    let metadata = file.metadata().map_err(|error| error.to_string())?;
    if metadata.is_dir() {
        return Err(format!("'{}' is a directory, not a file", path.display()));
    }
    if metadata.is_file() && metadata.len() > max_bytes {
        return Err(format!(
            "'{}' exceeds the maximum supported input size of {max_bytes} bytes",
            path.display()
        ));
    }
    read_bounded(file, max_bytes, &format!("'{}'", path.display()))
}

/// Preflight ZIP-based document archives before delegating to `anydoc`.
///
/// `anydoc`'s own `Package` enforces decompression limits on OOXML/ODF/EPUB,
/// but Excel workbooks (`.xlsx`, `.xlsm`, `.xlsb`) go directly to `calamine`,
/// which reads ZIP entries without decompression bounds. Checking every ZIP
/// archive here enforces entry-count, per-entry, and total decompressed byte
/// limits uniformly (including archives whose headers lie about entry sizes).
fn validate_zip_limits(
    bytes: &[u8],
    max_entries: usize,
    max_entry_bytes: u64,
    max_total_bytes: u64,
) -> Result<(), String> {
    let Ok(mut archive) = zip::ZipArchive::new(Cursor::new(bytes)) else {
        // Non-ZIP inputs (PDF, CSV, RTF, legacy OLE) and truncated archives
        // fall through so `anydoc` reports its format-specific diagnostic.
        return Ok(());
    };
    if archive.len() > max_entries {
        return Err(format!(
            "archive contains {} entries, exceeding the limit of {max_entries}",
            archive.len()
        ));
    }
    let mut total_decompressed: u64 = 0;
    for index in 0..archive.len() {
        let mut entry = match archive.by_index(index) {
            Ok(entry) => entry,
            Err(zip::result::ZipError::UnsupportedArchive(_)) => continue,
            Err(error) => return Err(format!("unreadable archive entry: {error}")),
        };
        if entry.size() > max_entry_bytes {
            return Err(format!(
                "archive entry exceeds the maximum decompressed size of {max_entry_bytes} bytes"
            ));
        }
        let remaining_total = max_total_bytes.saturating_sub(total_decompressed);
        let cap = max_entry_bytes.min(remaining_total);
        let actual = io::copy(
            &mut (&mut entry).take(cap.saturating_add(1)),
            &mut io::sink(),
        )
        .map_err(|error| format!("corrupt archive entry: {error}"))?;
        if actual > cap {
            return Err(if remaining_total < max_entry_bytes {
                format!(
                    "archive exceeds the maximum total decompressed size of {max_total_bytes} bytes"
                )
            } else {
                format!(
                    "archive entry exceeds the maximum decompressed size of {max_entry_bytes} bytes"
                )
            });
        }
        total_decompressed = total_decompressed.saturating_add(actual);
    }
    Ok(())
}

fn convert_contained<F>(f: F) -> Result<String, String>
where
    F: FnOnce() -> Result<String, String>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(result) => result,
        Err(_) => Err("document conversion aborted unexpectedly on malformed input".into()),
    }
}

fn convert(options: Options) -> Result<(), String> {
    let (bytes, format) = if options.input == OsStr::new("-") {
        if io::stdin().is_terminal() {
            return Err("stdin is a terminal; pipe or redirect a document into anydoc -".into());
        }
        let bytes = read_bounded(io::stdin(), MAX_INPUT_BYTES, "stdin")?;
        (bytes, options.format)
    } else {
        let path = PathBuf::from(&options.input);
        let bytes = read_input_file(&path, MAX_INPUT_BYTES)?;
        let format = match options.format {
            Some(format) => Some(format),
            None => Format::from_bytes(&bytes)
                .or_else(|| Format::from_path(&path))
                .ok_or_else(|| {
                    format!(
                        "unsupported: unrecognized file content and extension: {}",
                        path.display()
                    )
                })
                .map(Some)?,
        };
        (bytes, format)
    };

    validate_zip_limits(
        &bytes,
        MAX_ZIP_ENTRIES,
        MAX_ZIP_ENTRY_BYTES,
        MAX_ZIP_TOTAL_BYTES,
    )?;

    let markdown = convert_contained(|| {
        anydoc::to_markdown_bytes(&bytes, format).map_err(|error| error.to_string())
    })?;

    match options.output {
        Some(path) => fs::write(path, markdown).map_err(|error| error.to_string()),
        None => write_stdout(markdown.as_bytes()),
    }
}

fn write_stdout(bytes: &[u8]) -> Result<(), String> {
    match io::stdout().write_all(bytes) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        Err(error) => Err(error.to_string()),
    }
}

fn print_stdout(bytes: &[u8]) {
    // Help/version output is best effort, matching ordinary Unix CLI behavior.
    let _ = write_stdout(bytes);
}

fn fail(code: u8, message: &str) -> ExitCode {
    let _ = writeln!(io::stderr(), "anydoc: {message}");
    ExitCode::from(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_explicit_format_and_output() {
        assert_eq!(
            parse_args(vec![
                "report.data".into(),
                "--format=csv".into(),
                "-o".into(),
                "report.md".into(),
            ]),
            Ok(ParseOutcome::Convert(Options {
                input: "report.data".into(),
                output: Some("report.md".into()),
                format: Some(Format::Csv),
            }))
        );
    }

    #[test]
    fn rejects_multiple_inputs() {
        let error = parse_args(vec!["first.csv".into(), "second.csv".into()]).unwrap_err();
        assert!(error.contains("unexpected second input 'second.csv'"));
    }

    #[test]
    fn rejects_unknown_formats() {
        let error = parse_args(vec!["-".into(), "--format".into(), "yaml".into()]).unwrap_err();
        assert!(error.contains("invalid format 'yaml'"));
    }

    #[test]
    fn rejects_empty_output_path() {
        let error = parse_args(vec!["report.csv".into(), "--output=".into()]).unwrap_err();
        assert!(error.contains("non-empty path"), "{error}");

        let error = parse_args(vec!["report.csv".into(), "-o".into(), "".into()]).unwrap_err();
        assert!(error.contains("non-empty path"), "{error}");
    }

    #[test]
    fn read_bounded_rejects_oversized_input() {
        let data = [b'a'; 17];
        assert_eq!(read_bounded(&data[..16], 16, "test").unwrap().len(), 16);
        let error = read_bounded(&data[..], 16, "stdin").unwrap_err();
        assert!(error.contains("maximum supported input size"), "{error}");
    }

    #[test]
    fn validate_zip_limits_rejects_entry_count_entry_size_and_total_size() {
        use std::io::Write;
        use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

        let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        for name in ["a.txt", "b.txt", "c.txt"] {
            writer.start_file(name, opts).unwrap();
            writer.write_all(&[b'x'; 200]).unwrap();
        }
        let bytes = writer.finish().unwrap().into_inner();

        assert!(validate_zip_limits(&bytes, 3, 200, 600).is_ok());

        let err_count = validate_zip_limits(&bytes, 2, 200, 600).unwrap_err();
        assert!(err_count.contains("entries"), "{err_count}");

        let err_entry = validate_zip_limits(&bytes, 10, 100, 600).unwrap_err();
        assert!(
            err_entry.contains("maximum decompressed size"),
            "{err_entry}"
        );

        let err_total = validate_zip_limits(&bytes, 10, 300, 500).unwrap_err();
        assert!(
            err_total.contains("maximum total decompressed size"),
            "{err_total}"
        );
    }

    #[test]
    fn convert_contained_turns_panics_into_errors() {
        let err = convert_contained(|| -> Result<String, String> {
            panic!("simulated parser panic");
        })
        .unwrap_err();
        assert!(err.contains("aborted unexpectedly"), "{err}");
    }
}
