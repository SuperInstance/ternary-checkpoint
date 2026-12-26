# Changelog
All notable changes will be documented here.
## [0.2.0]

Files written by 0.1 still load, with two exceptions that now give an error: a per-channel file whose weight count does not divide by the channel count (its last values have no scale), and a file whose scales are not finite. 0.1 cannot read files written by 0.2.

### Fixed
- Per-channel checkpoints loaded every value with the first channel's scale. 0.1 files now load with each channel's own scale.
- The threshold was chosen as if the scale were 1, which stored many small weights as zero. Threshold and scale are now fitted together, per channel.
- A changed header or scale loaded without an error. New files (format version 2) hash everything.
- A malformed file or a short slice could panic.
- Two saves of one step in one second overwrote each other.
- One damaged `.meta` file stopped all saving. Pruning now removes only files in the checkpoint folder.

### Changed
- `save` refuses NaN or infinite input, `max_checkpoints == 0`, and weights that do not divide into the channels. Limits are listed in the README.
- Code reading `merkle_root` itself should call `TernaryCheckpoint::verify`.
- The examples `advanced` and `tutorial` did not compile and are removed.

### Added
- `CheckpointManager::scan`, `TernaryCheckpoint::{seal, verify}`, `VERSION_SEALED`, `MAX_WEIGHTS`, `MAX_DIMS`, `MAX_CHANNELS`, `CheckpointError` and `Scan` exports.

## [0.1.0] - 2026-06-08
### Added
- Initial release
