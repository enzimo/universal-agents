use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use ua_cedar_authorizer::access::{AccessEvaluator, MAX_REQUEST_LINE_BYTES, decide_line};

fn main() {
    if let Err(error) = run() {
        eprintln!("ua-cedar-authorizer: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    if !matches!(args.command.as_str(), "validate-access" | "serve-access") {
        return Err(format!(
            "unsupported command {:?}\n{}",
            args.command,
            usage()
        ));
    }
    let evaluator = AccessEvaluator::load(&args.policy_path, &args.schema_path)?;
    if args.command == "validate-access" {
        // Load and strictly validate the policy set, print the ready line, exit.
        return write_json(&evaluator.ready());
    }
    let stdin = io::stdin();
    let stdout = io::stdout();
    serve_access_io(
        &evaluator,
        &mut stdin.lock(),
        &mut stdout.lock(),
        MAX_REQUEST_LINE_BYTES,
    )
}

struct CliArgs {
    command: String,
    policy_path: PathBuf,
    schema_path: PathBuf,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut args = env::args().skip(1);
    let command = args.next().ok_or_else(usage)?;
    let mut policy_path = None;
    let mut schema_path = None;
    while let Some(arg) = args.next() {
        let value = args.next().ok_or_else(usage)?;
        match arg.as_str() {
            "--policy" => policy_path = Some(PathBuf::from(value)),
            "--schema" => schema_path = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown argument {arg:?}\n{}", usage())),
        }
    }
    Ok(CliArgs {
        command,
        policy_path: policy_path.ok_or_else(usage)?,
        schema_path: schema_path.ok_or_else(usage)?,
    })
}

fn usage() -> String {
    "usage: ua-cedar-authorizer <serve-access|validate-access> --policy <path> --schema <path>"
        .to_owned()
}

enum BoundedLine {
    Eof,
    Line(Vec<u8>),
    TooLong,
}

/// Read one `\n`-delimited line without buffering more than `max_bytes`.
///
/// When a line exceeds `max_bytes`, the remaining bytes through `\n` (or EOF)
/// are discarded in constant memory so subsequent lines stay framed.
fn read_bounded_line(reader: &mut impl BufRead, max_bytes: usize) -> io::Result<BoundedLine> {
    let mut buf = Vec::new();
    let mut too_long = false;
    loop {
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            return Ok(if too_long {
                BoundedLine::TooLong
            } else if buf.is_empty() {
                BoundedLine::Eof
            } else {
                BoundedLine::Line(buf)
            });
        }
        if let Some(newline_pos) = chunk.iter().position(|&b| b == b'\n') {
            if !too_long {
                if buf.len().saturating_add(newline_pos) > max_bytes {
                    too_long = true;
                    buf.clear();
                } else {
                    buf.extend_from_slice(&chunk[..newline_pos]);
                }
            }
            reader.consume(newline_pos + 1);
            return Ok(if too_long {
                BoundedLine::TooLong
            } else {
                BoundedLine::Line(buf)
            });
        }
        let chunk_len = chunk.len();
        if !too_long {
            if buf.len().saturating_add(chunk_len) > max_bytes {
                too_long = true;
                buf.clear();
                buf.shrink_to_fit();
            } else {
                buf.extend_from_slice(chunk);
            }
        }
        reader.consume(chunk_len);
    }
}

/// One JSON request per line on `reader`, one decision per line on `writer`.
fn serve_access_io(
    evaluator: &AccessEvaluator,
    reader: &mut impl BufRead,
    writer: &mut impl Write,
    max_line_bytes: usize,
) -> Result<(), String> {
    write_json_to(writer, &evaluator.ready())?;
    loop {
        match read_bounded_line(reader, max_line_bytes)
            .map_err(|error| format!("stdin read failed: {error}"))?
        {
            BoundedLine::Eof => break,
            BoundedLine::TooLong => {
                let denial = evaluator.failed_decision(
                    "unknown",
                    "protocol_request_too_large",
                    format!("request line exceeds maximum size of {max_line_bytes} bytes"),
                );
                write_json_to(writer, &denial)?;
            }
            BoundedLine::Line(bytes) => {
                let decision = match String::from_utf8(bytes) {
                    Ok(line) => {
                        if line.trim().is_empty() {
                            continue;
                        }
                        decide_line(evaluator, &line)
                    }
                    Err(_) => evaluator.failed_decision(
                        "unknown",
                        "protocol_request_invalid",
                        "request line is not valid UTF-8".to_owned(),
                    ),
                };
                write_json_to(writer, &decision)?;
            }
        }
    }
    Ok(())
}

fn write_json(value: &impl serde::Serialize) -> Result<(), String> {
    let stdout = io::stdout();
    let mut handle = stdout.lock();
    write_json_to(&mut handle, value)
}

fn write_json_to(handle: &mut impl Write, value: &impl serde::Serialize) -> Result<(), String> {
    serde_json::to_writer(&mut *handle, value)
        .map_err(|error| format!("stdout serialization failed: {error}"))?;
    handle
        .write_all(b"\n")
        .map_err(|error| format!("stdout write failed: {error}"))?;
    handle
        .flush()
        .map_err(|error| format!("stdout flush failed: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::io::Cursor;

    fn test_evaluator(name: &str) -> AccessEvaluator {
        let dir =
            std::env::temp_dir().join(format!("ua-cedar-main-test-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let policy_path = dir.join("policies.cedar");
        let schema_path = dir.join("schema.cedarschema");
        std::fs::write(
            &policy_path,
            r#"@id("tpl:grant") permit (principal == ?principal, action == Action::"level.read", resource == ?resource);"#,
        )
        .unwrap();
        std::fs::write(
            &schema_path,
            r#"entity User; entity Tool; action "level.read" appliesTo { principal: [User], resource: [Tool] };"#,
        )
        .unwrap();
        let eval = AccessEvaluator::load(&policy_path, &schema_path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        eval
    }

    #[test]
    fn oversized_and_invalid_utf8_lines_fail_closed_and_preserve_framing() {
        let evaluator = test_evaluator("framing");
        let valid_req = json!({
            "request_id": "req-after",
            "links": [{
                "template": "tpl:grant",
                "id": "grant:1",
                "principal": {"type": "User", "id": "alice"},
                "resource": {"type": "Tool", "id": "gh"}
            }],
            "entities": [
                {"uid": {"type": "User", "id": "alice"}, "attrs": {}, "parents": []},
                {"uid": {"type": "Tool", "id": "gh"}, "attrs": {}, "parents": []}
            ],
            "principal": {"type": "User", "id": "alice"},
            "action": "level.read",
            "resource": {"type": "Tool", "id": "gh"}
        })
        .to_string();

        let mut input = Vec::new();
        // Line 1: oversized (exceeds 1024-byte test limit).
        input.extend_from_slice(&[b'x'; 2048]);
        input.push(b'\n');
        // Line 2: invalid UTF-8 bytes.
        input.extend_from_slice(&[0xff, 0xfe, b'\n']);
        // Line 3: valid request proving framing recovered cleanly.
        input.extend_from_slice(valid_req.as_bytes());
        input.push(b'\n');

        let mut reader = Cursor::new(input);
        let mut output = Vec::new();
        serve_access_io(&evaluator, &mut reader, &mut output, 1024).unwrap();

        let text = String::from_utf8(output).unwrap();
        let lines: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(lines.len(), 4, "ready + 3 decisions: {lines:?}");
        assert_eq!(lines[0]["message_type"], "access_ready");
        assert_eq!(lines[1]["ok"], false);
        assert_eq!(lines[1]["allowed"], false);
        assert_eq!(lines[1]["error_code"], "protocol_request_too_large");
        assert_eq!(lines[2]["ok"], false);
        assert_eq!(lines[2]["allowed"], false);
        assert_eq!(lines[2]["error_code"], "protocol_request_invalid");
        assert_eq!(lines[3]["request_id"], "req-after");
        assert_eq!(lines[3]["ok"], true);
        assert_eq!(lines[3]["allowed"], true);
    }
}
