use crate::calibrate::{CalibrationMode, Calibrator, MAX_CHANNELS};
use crate::format::TernaryCheckpoint;
use crate::pack;
use crate::unpack;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// The most weights one checkpoint may hold.
pub const MAX_WEIGHTS: usize = 1 << 28;
/// The most dimensions a shape may have.
pub const MAX_DIMS: usize = 64;
/// The largest checkpoint file that `load` reads.
const MAX_FILE_BYTES: u64 = (MAX_WEIGHTS / 4 + MAX_CHANNELS * 4 + 4096) as u64;
/// The largest metadata file that is read.
const MAX_META_BYTES: u64 = 64 * 1024;

/// Errors for checkpoint operations.
#[derive(Error, Debug)]
pub enum CheckpointError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Serialization error: {0}")]
    Serialization(String),
    #[error("Integrity check failed: merkle root mismatch")]
    IntegrityFailed,
    #[error("No checkpoints found")]
    NoCheckpoints,
    #[error("Invalid checkpoint: {0}")]
    Invalid(String),
}

/// Metadata for a saved checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CheckpointMeta {
    /// Unique identifier (timestamp-based).
    pub id: String,
    /// Step number.
    pub step: u64,
    /// Validation loss.
    pub validation_loss: f32,
    /// File path.
    pub path: PathBuf,
    /// Timestamp (seconds since epoch).
    pub timestamp: u64,
}

/// What [`CheckpointManager::scan`] found: the readable records, best first,
/// and each metadata file that could not be read, with the reason.
pub type Scan = (Vec<CheckpointMeta>, Vec<(PathBuf, CheckpointError)>);

/// Manages saving, loading, and pruning ternary model checkpoints.
pub struct CheckpointManager {
    /// Directory for storing checkpoints.
    directory: PathBuf,
    /// Maximum number of checkpoints to keep.
    max_checkpoints: usize,
    /// Calibration mode.
    calibration_mode: CalibrationMode,
}

impl CheckpointManager {
    /// Create a new checkpoint manager.
    pub fn new(directory: impl Into<PathBuf>, max_checkpoints: usize) -> Self {
        Self {
            directory: directory.into(),
            max_checkpoints,
            calibration_mode: CalibrationMode::PerTensor,
        }
    }

    /// Set the calibration mode.
    pub fn with_calibration_mode(mut self, mode: CalibrationMode) -> Self {
        self.calibration_mode = mode;
        self
    }

    /// Save a checkpoint with the given weights and metadata.
    pub fn save(
        &self,
        weights: &[f32],
        shape: &[usize],
        step: u64,
        validation_loss: f32,
    ) -> Result<CheckpointMeta, CheckpointError> {
        let invalid = |m: &str| Err(CheckpointError::Invalid(m.to_string()));
        if self.max_checkpoints == 0 {
            return invalid("max_checkpoints is 0, so nothing would be kept");
        }
        if weights.len() > MAX_WEIGHTS || shape.len() > MAX_DIMS {
            return invalid("too many weights or dimensions");
        }
        if !validation_loss.is_finite() || weights.iter().any(|w| !w.is_finite()) {
            return invalid("weights and validation loss must be finite");
        }
        let channels = match self.calibration_mode {
            CalibrationMode::PerTensor => 1,
            CalibrationMode::PerChannel { channel_size, .. } => channel_size,
        };
        if channels == 0
            || channels > MAX_CHANNELS
            || weights.len().checked_rem(channels) != Some(0)
        {
            return invalid("the weights do not divide into that many channels");
        }

        // Each channel is fitted on its own: threshold first, then its scale.
        let size = weights.len() / channels;
        let mut threshold = f32::MAX;
        let mut scales = Vec::with_capacity(channels);
        let mut ternary = Vec::with_capacity(weights.len());
        for ch in 0..channels {
            let block = &weights[ch * size..(ch + 1) * size];
            let calibrator = Calibrator::new(CalibrationMode::PerTensor);
            let t = calibrator.find_optimal_threshold(block);
            scales.push(calibrator.with_threshold(t).per_tensor_scale(block));
            ternary.extend(block.iter().map(|&w| {
                if w > t {
                    1i8
                } else if w < -t {
                    -1
                } else {
                    0
                }
            }));
            threshold = threshold.min(t);
        }

        let mut checkpoint = TernaryCheckpoint::new(
            shape.to_vec(),
            weights.len(),
            threshold,
            scales,
            pack::pack_ternary(&ternary),
            [0; 32],
        );
        checkpoint.seal();
        let data = checkpoint
            .serialize()
            .map_err(|e| CheckpointError::Serialization(e.to_string()))?;

        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        fs::create_dir_all(&self.directory)?;
        let (id, path) = self.claim_name(&format!("ckpt_step{}_{}", step, timestamp))?;
        let meta = CheckpointMeta {
            id,
            step,
            validation_loss,
            path,
            timestamp,
        };

        // Data first, then metadata: a record is listed only once both are whole.
        let meta_path = self.directory.join(format!("{}.meta", meta.id));
        let written = write_atomic(&meta.path, &data).and_then(|()| {
            let meta_data = serde_json::to_vec_pretty(&meta)
                .map_err(|e| CheckpointError::Serialization(e.to_string()))?;
            write_atomic(&meta_path, &meta_data)
        });
        if let Err(e) = written {
            // `scan` built this path inside our folder.
            let _ = fs::remove_file(&meta.path);
            return Err(e);
        }

        // Prune old checkpoints
        self.prune()?;

        Ok(meta)
    }

    /// Reserve an unused `<base>.bin`, so that no save overwrites another.
    fn claim_name(&self, base: &str) -> Result<(String, PathBuf), CheckpointError> {
        let mut id = base.to_string();
        for n in 1u64.. {
            let path = self.directory.join(format!("{id}.bin"));
            if !self.directory.join(format!("{id}.meta")).exists() {
                match fs::File::options().write(true).create_new(true).open(&path) {
                    Ok(_) => return Ok((id, path)),
                    Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
                    Err(e) => return Err(e.into()),
                }
            }
            id = format!("{base}_{n}");
        }
        unreachable!("the folder cannot hold u64::MAX files")
    }

    /// Load a checkpoint from the given path.
    ///
    /// Files written by version 0.1 have no check over their header and scales.
    pub fn load(&self, path: &Path) -> Result<Vec<f32>, CheckpointError> {
        let data = read_bounded(path, MAX_FILE_BYTES)?;
        let checkpoint = TernaryCheckpoint::deserialize(&data)
            .map_err(|e| CheckpointError::Serialization(e.to_string()))?;

        // Verify integrity
        if !checkpoint.verify() {
            return Err(CheckpointError::IntegrityFailed);
        }

        let header = &checkpoint.header;
        let (trits, channels) = (header.num_trits, checkpoint.scales.len());
        if trits > MAX_WEIGHTS
            || header.num_packed != checkpoint.packed_data.len()
            || checkpoint.packed_data.len() != trits.div_ceil(16)
            || header.num_scales != channels
            || channels == 0
            || trits.checked_rem(channels) != Some(0)
            || checkpoint.scales.iter().any(|s| !s.is_finite())
        {
            return Err(CheckpointError::Invalid(format!(
                "{trits} weights, {} words and {channels} scales do not fit together",
                checkpoint.packed_data.len()
            )));
        }

        let size = (trits / channels).max(1);
        let mut values = unpack::unpack(&checkpoint.packed_data, trits);
        for (block, scale) in values.chunks_mut(size).zip(&checkpoint.scales) {
            block.iter_mut().for_each(|v| *v *= scale);
        }
        Ok(values)
    }

    /// Read every record in the folder. A damaged one does not hide the others.
    ///
    /// The `id` and `path` of each record are taken from the metadata file's own
    /// name, so a folder can be moved.
    pub fn scan(&self) -> Result<Scan, CheckpointError> {
        let (mut good, mut damaged) = (Vec::new(), Vec::new());

        for entry in fs::read_dir(&self.directory)? {
            let path = entry?.path();
            if path.extension().is_none_or(|e| e != "meta") {
                continue;
            }
            let meta = read_bounded(&path, MAX_META_BYTES).and_then(|data| {
                serde_json::from_slice::<CheckpointMeta>(&data)
                    .map_err(|e| CheckpointError::Serialization(e.to_string()))
            });
            match (meta, path.file_stem().and_then(|s| s.to_str())) {
                (Ok(mut meta), Some(stem)) => {
                    meta.id = stem.to_string();
                    meta.path = self.directory.join(format!("{stem}.bin"));
                    good.push(meta);
                }
                (Ok(_), None) => damaged.push((
                    path,
                    CheckpointError::Invalid("the file name is not UTF-8".to_string()),
                )),
                (Err(e), _) => damaged.push((path, e)),
            }
        }

        // Sort by validation loss (ascending = best first)
        good.sort_by(|a, b| a.validation_loss.total_cmp(&b.validation_loss));

        Ok((good, damaged))
    }

    /// List all saved checkpoints sorted by validation loss (best first).
    /// Fails if any record is damaged; [`scan`](Self::scan) returns the others.
    pub fn list(&self) -> Result<Vec<CheckpointMeta>, CheckpointError> {
        let (good, damaged) = self.scan()?;
        match damaged.first() {
            Some((path, e)) => Err(CheckpointError::Serialization(format!(
                "{}: {e}",
                path.display()
            ))),
            None => Ok(good),
        }
    }

    /// Get the best checkpoint (lowest validation loss).
    pub fn best(&self) -> Result<Option<CheckpointMeta>, CheckpointError> {
        let list = self.list()?;
        Ok(list.into_iter().next())
    }

    /// Prune checkpoints, keeping only the N best by validation loss.
    fn prune(&self) -> Result<(), CheckpointError> {
        let (mut checkpoints, _damaged) = self.scan()?;

        if checkpoints.len() <= self.max_checkpoints {
            return Ok(());
        }

        // Keep the best N, remove the rest
        let to_remove = checkpoints.split_off(self.max_checkpoints);

        for meta in to_remove {
            let _ = fs::remove_file(&meta.path);
            let meta_path = self.directory.join(format!("{}.meta", meta.id));
            let _ = fs::remove_file(meta_path);
        }

        Ok(())
    }
}

/// Read a regular file of at most `limit` bytes.
fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, CheckpointError> {
    if !fs::metadata(path)?.is_file() {
        return Err(CheckpointError::Invalid("not a regular file".to_string()));
    }
    let mut data = Vec::new();
    fs::File::open(path)?
        .take(limit + 1)
        .read_to_end(&mut data)?;
    if data.len() as u64 > limit {
        return Err(CheckpointError::Invalid(format!(
            "file is longer than {limit} bytes"
        )));
    }
    Ok(data)
}

/// Write to a temporary file beside `path`, then rename it into place.
fn write_atomic(path: &Path, data: &[u8]) -> Result<(), CheckpointError> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let result = fs::File::create(&tmp)
        .and_then(|mut f| f.write_all(data).and_then(|()| f.sync_all()))
        .and_then(|()| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    Ok(result?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn make_manager(max: usize) -> (TempDir, CheckpointManager) {
        let dir = TempDir::new().unwrap();
        let mgr = CheckpointManager::new(dir.path().to_path_buf(), max);
        (dir, mgr)
    }

    #[test]
    fn test_save_and_load() {
        let (_dir, mgr) = make_manager(5);
        let weights: Vec<f32> = vec![1.0, -1.0, 0.05, 2.0, -0.5, 0.8, -1.2, 3.0];
        let meta = mgr.save(&weights, &[2, 4], 100, 0.5).unwrap();
        let loaded = mgr.load(&meta.path).unwrap();
        // Should have same length
        assert_eq!(loaded.len(), weights.len());
    }

    #[test]
    fn test_list_checkpoints() {
        let (_dir, mgr) = make_manager(10);
        mgr.save(&[1.0f32, -1.0, 0.5], &[3], 1, 0.8).unwrap();
        mgr.save(&[1.0f32, -1.0, 0.5], &[3], 2, 0.5).unwrap();
        mgr.save(&[1.0f32, -1.0, 0.5], &[3], 3, 0.3).unwrap();

        let list = mgr.list().unwrap();
        assert_eq!(list.len(), 3);
        // Should be sorted by loss ascending
        assert!(list[0].validation_loss <= list[1].validation_loss);
        assert!(list[1].validation_loss <= list[2].validation_loss);
    }

    #[test]
    fn test_best_checkpoint() {
        let (_dir, mgr) = make_manager(10);
        mgr.save(&[1.0f32, -1.0], &[2], 1, 0.9).unwrap();
        mgr.save(&[1.0f32, -1.0], &[2], 2, 0.3).unwrap();
        mgr.save(&[1.0f32, -1.0], &[2], 3, 0.6).unwrap();

        let best = mgr.best().unwrap().unwrap();
        assert!((best.validation_loss - 0.3).abs() < 1e-5);
    }

    #[test]
    fn test_prune() {
        let (_dir, mgr) = make_manager(2);
        mgr.save(&[1.0f32], &[1], 1, 0.9).unwrap();
        mgr.save(&[1.0f32], &[1], 2, 0.3).unwrap();
        mgr.save(&[1.0f32], &[1], 3, 0.6).unwrap();

        let list = mgr.list().unwrap();
        assert_eq!(list.len(), 2);
        // Should keep the 2 best (0.3 and 0.6)
        assert!((list[0].validation_loss - 0.3).abs() < 1e-5);
        assert!((list[1].validation_loss - 0.6).abs() < 1e-5);
    }

    #[test]
    fn test_empty_weights() {
        let (_dir, mgr) = make_manager(5);
        let result = mgr.save(&[], &[], 1, 1.0);
        // Should succeed (empty weights are valid)
        assert!(result.is_ok());
    }

    #[test]
    fn test_load_nonexistent() {
        let (_dir, mgr) = make_manager(5);
        let result = mgr.load(Path::new("/nonexistent/file.bin"));
        assert!(result.is_err());
    }

    #[test]
    fn test_no_checkpoints() {
        let (_dir, mgr) = make_manager(5);
        let best = mgr.best().unwrap();
        assert!(best.is_none());
    }
}
