//! Entry point for the `ua-telemetry` binary.

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|arg| arg == "--version" || arg == "-V") {
        println!("ua-telemetry {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    eprintln!(
        "ua-telemetry {} (full CLI commands are added in upcoming checkpoints)",
        env!("CARGO_PKG_VERSION")
    );
    std::process::exit(2);
}
