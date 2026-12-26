//! Regression tests and brute-force comparisons.
use std::path::Path;
use ternary_checkpoint::*;

fn per_channel(n: usize) -> CalibrationMode {
    CalibrationMode::PerChannel {
        channel_dim: 0,
        channel_size: n,
    }
}
fn manager(d: &Path, keep: usize) -> CheckpointManager {
    CheckpointManager::new(d, keep)
}
fn rnd(seed: &mut u64, n: u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed % n
}
fn mse(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| ((*x - *y) as f64).powi(2))
        .sum()
}
/// Slow and plain: the best error of `s * t` over every choice of t in {-1,0,1}^n,
/// with the best s for each choice.
fn brute(w: &[f32]) -> f64 {
    let mut best = f64::MAX;
    for code in 0..3u32.pow(w.len() as u32) {
        let t: Vec<f64> = (0..w.len())
            .map(|i| (code / 3u32.pow(i as u32) % 3) as f64 - 1.0)
            .collect();
        let tt: f64 = t.iter().map(|x| x * x).sum();
        let wt: f64 = w.iter().zip(&t).map(|(w, t)| *w as f64 * t).sum();
        let s = if tt == 0.0 { 0.0 } else { wt / tt };
        let e = w
            .iter()
            .zip(&t)
            .map(|(w, t)| (*w as f64 - s * t).powi(2))
            .sum();
        best = f64::min(best, e);
    }
    best
}

#[test]
fn loaded_values_are_the_best_ternary_fit_per_channel() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for case in 0..300 {
        let channels = 1 + rnd(&mut seed, 3) as usize;
        let len = 1 + rnd(&mut seed, 3) as usize;
        let w: Vec<f32> = (0..channels * len)
            .map(|i| (rnd(&mut seed, 41) as f32 - 20.0) * 0.001 * (1 + i / len * 100) as f32)
            .collect();
        let d = tempfile::tempdir().unwrap();
        for mode in [per_channel(channels), CalibrationMode::PerTensor] {
            let m = manager(d.path(), 100).with_calibration_mode(mode.clone());
            let got = m
                .load(&m.save(&w, &[channels, len], 1, 0.0).unwrap().path)
                .unwrap();
            let size = if mode == CalibrationMode::PerTensor {
                w.len()
            } else {
                len
            };
            for (a, b) in w.chunks(size).zip(got.chunks(size)) {
                let (have, want) = (mse(a, b), brute(a));
                assert!(
                    have <= want + 1e-9 + want * 1e-5,
                    "case {case}: {a:?} -> {b:?}"
                );
            }
        }
    }
}

#[test]
fn a_published_per_channel_file_loads_with_each_channel_scale() {
    let d = tempfile::tempdir().unwrap();
    let got = manager(d.path(), 1)
        .load(Path::new("tests/data/v0.1.0-per-channel.bin"))
        .unwrap();
    assert_eq!(got, [1.0, -1.0, 3.0, -3.0]);
}

#[test]
fn no_changed_byte_loads_silently() {
    let d = tempfile::tempdir().unwrap();
    let m = manager(d.path(), 1);
    let meta = m.save(&[1.0, -1.0, 0.0, 1.0], &[4], 1, 0.5).unwrap();
    let good = std::fs::read(&meta.path).unwrap();
    let bad = d.path().join("bad");
    for i in 0..good.len() {
        for bit in [1u8, 0x80] {
            let mut b = good.clone();
            b[i] ^= bit;
            std::fs::write(&bad, &b).unwrap();
            assert!(m.load(&bad).is_err(), "byte {i} bit {bit}");
        }
        std::fs::write(&bad, &good[..i]).unwrap();
        assert!(m.load(&bad).is_err(), "cut at {i}");
    }
}

#[test]
fn a_file_claiming_too_many_weights_is_an_error() {
    let d = tempfile::tempdir().unwrap();
    for trits in [17usize, usize::MAX] {
        let c = TernaryCheckpoint::new(
            vec![trits],
            trits,
            0.0,
            vec![1.0],
            vec![0],
            MerkleTree::build(&[0]).root(),
        );
        let p = d.path().join("c");
        std::fs::write(&p, c.serialize().unwrap()).unwrap();
        assert!(manager(d.path(), 1).load(&p).is_err());
    }
}

#[test]
fn short_inputs_to_public_functions_do_not_panic() {
    assert_eq!(unpack(&[], usize::MAX).len(), 0);
    assert_eq!(unpack::unpack_to_ternary(&[0], 99).len(), 16);
    assert_eq!(pack::extract_trit(0, 99), 0);
    assert!(Calibrator::new(per_channel(0))
        .per_channel_scales(&[1.0])
        .is_empty());
    assert!(Calibrator::new(per_channel(usize::MAX))
        .per_channel_scales(&[1.0])
        .is_empty());
}

#[test]
fn inputs_that_cannot_be_stored_are_refused() {
    let d = tempfile::tempdir().unwrap();
    let m = manager(d.path(), 3);
    for bad in [f32::NAN, f32::INFINITY] {
        assert!(m.save(&[1.0, bad], &[2], 1, 0.0).is_err());
        assert!(m.save(&[1.0], &[1], 1, bad).is_err());
    }
    for n in [0, 3] {
        let m = manager(d.path(), 3).with_calibration_mode(per_channel(n));
        assert!(m.save(&[1.0; 4], &[4], 1, 0.0).is_err());
    }
    assert!(manager(d.path(), 0).save(&[1.0], &[1], 1, 0.0).is_err());
    let big = m.save(&[3e38, 3e38], &[2], 1, 0.0).unwrap();
    assert_eq!(m.load(&big.path).unwrap(), [3e38, 3e38]);
}

#[test]
fn two_saves_of_one_step_do_not_overwrite() {
    let d = tempfile::tempdir().unwrap();
    let m = manager(d.path(), 5);
    let a = m.save(&[1.0], &[1], 7, 0.1).unwrap();
    let b = m.save(&[2.0], &[1], 7, 0.2).unwrap();
    assert_eq!(m.load(&a.path).unwrap(), [1.0]);
    assert_eq!(m.load(&b.path).unwrap(), [2.0]);
}

#[test]
fn pruning_stays_inside_the_folder_and_damaged_records_are_reported() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("ckpts");
    std::fs::create_dir(&dir).unwrap();
    let outside = root.path().join("keep.txt");
    std::fs::write(&outside, "mine").unwrap();
    let meta = format!(
        r#"{{"id":"../keep","step":0,"validation_loss":9.0,"path":{:?},"timestamp":0}}"#,
        outside
    );
    std::fs::write(dir.join("odd.meta"), meta).unwrap();
    std::fs::write(dir.join("broken.meta"), "{").unwrap();
    let m = manager(&dir, 1);
    let saved = m.save(&[1.0], &[1], 1, 0.1).unwrap();
    assert!(outside.exists());
    assert!(m.list().is_err());
    let (good, damaged) = m.scan().unwrap();
    assert_eq!(good, [saved]);
    assert_eq!(damaged.len(), 1);
}
