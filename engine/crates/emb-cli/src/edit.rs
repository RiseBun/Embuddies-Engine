//! Publish an edited scene only after validation. Never overwrite a revision.
use std::{ffi::OsString, fs, io::Write, path::PathBuf};
const HELP:&str="emb edit SCENE.json PATCH.json [NEW_SCENE.json]\nOmit the output path for a dry run. Prints a JSON revision and bounds report.";
pub fn run(mut args: impl Iterator<Item = OsString>) -> Result<(), Box<dyn std::error::Error>> {
    let src = args.next().ok_or(HELP)?;
    if src == "--help" || src == "-h" {
        println!("{HELP}");
        return Ok(());
    }
    let patch = args.next().ok_or(HELP)?;
    let output = args.next().map(PathBuf::from);
    if args.next().is_some() {
        return Err(HELP.into());
    }
    let (doc, report) =
        emb_world::edit::edit(&emb_world::mjcf::read_scene(src)?, &fs::read_to_string(patch)?)?;
    if let Some(path) = output {
        let tmp = path.with_extension(format!(
            "{}.{}.stage",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        let mut file = fs::File::create_new(&tmp)?;
        let publish = (|| -> std::io::Result<()> {
            file.write_all(doc.as_bytes())?;
            file.sync_all()?;
            drop(file);
            fs::hard_link(&tmp, path)
        })();
        let cleaned = fs::remove_file(&tmp);
        publish?;
        cleaned?;
    }
    println!("{report}");
    Ok(())
}
