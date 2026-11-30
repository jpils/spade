#![allow(unused)]

mod args;
mod commands;
mod config;

use clap::{Parser, parser};
use args::{Cli, Commands}; use config::ConfigSpec;

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Analyze(args) => {
            let spec = ConfigSpec::load(&args.config)?;
            commands::analyze::run(&spec, &args)?;
        }
    }
    
    Ok(())

}
