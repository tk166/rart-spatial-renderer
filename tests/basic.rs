//! 骨架判据：WAV 往返、场景 JSON、位姿插值。

use rart_spatial::pose::PoseSource;
use rart_spatial::wav::{read_wav, write_wav_16, Audio};
use rart_spatial::{ReplayPose, Scene, StaticPose};

#[test]
fn wav_roundtrip() {
    let fs = 48000.0;
    let n = 1000;
    let l: Vec<f32> = (0..n).map(|i| (i as f32 * 0.01).sin() * 0.5).collect();
    let r: Vec<f32> = (0..n).map(|i| (i as f32 * 0.02).sin() * 0.25).collect();
    let a = Audio { fs, channels: vec![l.clone(), r.clone()] };
    let p = std::env::temp_dir().join("rart_spatial_rt.wav");
    write_wav_16(&a, &p).unwrap();
    let back = read_wav(&std::fs::read(&p).unwrap()).unwrap();
    assert_eq!(back.n_ch(), 2);
    assert_eq!(back.frames(), n);
    assert!((back.fs - fs).abs() < 1e-9);
    // 16-bit 量化误差 ≤ 1/32767
    let e = back.channels[0].iter().zip(&l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("最大量化误差 {e:.2e}（应 ≤ 3.1e−5）");
    assert!(e <= 1.0 / 32767.0 + 1e-8);
    let _ = std::fs::remove_file(&p);
}

#[test]
fn scene_json_roundtrip() {
    let s = Scene::default();
    let j = s.to_json_pretty();
    let back: Scene = serde_json::from_str(&j).unwrap();
    assert_eq!(back.listener, s.listener);
    assert_eq!(back.sources.len(), s.sources.len());
    assert_eq!(back.sources[0].pos, s.sources[0].pos);
}

#[test]
fn static_yaw_is_rotation_about_z() {
    let p = StaticPose::yaw_deg(90.0);
    let f = p.at(0);
    // 与 rart_core::pose::math / hrtf 一致（X前 / Y左 / Z上）：yaw +90° 绕 +Z 把 +X 转到 +Y
    let v = f.q.rotate([1.0, 0.0, 0.0]);
    println!("yaw90 把 +x 转到 {:?}", v);
    assert!((v[0]).abs() < 1e-9 && (v[1] - 1.0).abs() < 1e-9 && v[2].abs() < 1e-9, "旋转方向不对: {v:?}");
}

#[test]
fn replay_pose_interpolates_and_clamps() {
    let dir = std::env::temp_dir().join("rart_pose.jsonl");
    std::fs::write(&dir, "{\"t_us\":0,\"q\":[1,0,0,0]}\n{\"t_us\":10000,\"q\":[0.7071,0,0.7071,0]}\n").unwrap();
    let r = ReplayPose::from_jsonl(&dir).unwrap();
    assert_eq!(r.n_frames(), 2);
    let mid = r.at(5000);
    // 0° 与 90° 的中点应是 45°
    let v = mid.q.rotate([1.0, 0.0, 0.0]);
    println!("中点姿态把 +x 转到 {v:?}（应 ≈ (0.707, 0, −0.707)）");
    assert!((v[0] - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.01);
    // 超出范围夹到端点（不能返回 None，否则声像会"冻住"）
    assert!((r.at(0).q.w - 1.0).abs() < 1e-6);
    // 末端应夹到**最后一帧**（[0.7071,0,0.7071,0] ⇒ w≈0.707），不是 w≈0
    assert!((r.at(999_999).q.w - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-3);
    let _ = std::fs::remove_file(&dir);
}
