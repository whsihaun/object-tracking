#!/usr/bin/env python3
"""Hardware-free tests for src/kalman.py (docs/design/07 sections 3-4, docs/design/09 stage 4).

Synthetic trajectories only; no camera, servo or laser. Standard library + system numpy:

    python3 tests/test_kalman.py          (or: python3 -m pytest tests/test_kalman.py)

Exit status 1 on any failure. Positive controls: the consistency check must reject filters with a
wrong R or Q; the latency check must reject the uncompensated estimate; the seed replication must
tell a 10x noisier control run apart; without the gate the outlier must move the estimate; a filter
fed with nominal frame times instead of capture times must do much worse. The last test checks the
preconditions (steps, accepted / rejected / coasting / lost all seen, every control detected).

Assumed values (nothing measured yet): positions in px, 60 Hz frames with 1 ms timestamp jitter and
5 % dropped frames, detection noise 0.5 px, q = 1e4 px^2/s^5 (1e6 for the circle), latency L = 0.10 s.
q is a tuning value for the real mover trajectories; these tests check behaviour, not the tuning.
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import kalman as K                # noqa: E402

FPS, JITTER_S, DROP = 60.0, 0.001, 0.05
NOISE_PX, Q_PSD, L_S = 0.5, 1e4, 0.10
SEEN = {"steps": 0, "accepted": 0, "rejected": 0, "coasting": 0, "lost": 0, "positions": set(),
        "controls": set()}
CONTROLS = {"R/10", "Rx10", "Qx100", "Q/100", "no_compensation", "noisy_replicate", "nominal_time",
            "no_gate", "circle_no_compensation", "circle_small_q", "wrong_q_matrix", "no_acceleration_term"}


def make_cfg(**change):
    base = dict(jerk_psd=Q_PSD, meas_var=NOISE_PX ** 2, init_vel_std=500.0, init_acc_std=5000.0)
    return K.KalmanConfig(**{**base, **change})


def frame_times(rng, n, drop=DROP, t0=1000.0):
    """Capture times: 1/FPS steps, some frames dropped (2 steps), plus timestamp jitter."""
    ts, t = [], t0
    for _ in range(n):
        t += (2 if rng.random() < drop else 1) / FPS
        ts.append(t + rng.normal(0.0, JITTER_S))
    return np.array(ts)


def note(tr):
    for k in ("steps", "accepted", "rejected"):
        SEEN[k] += tr.stats[k]
    SEEN["lost"] += tr.stats["tracks_lost"]


def independent_f(dt):
    """Transition of [p, v, a] written out from p(t + dt) = p + v dt + a dt^2 / 2 (not from src)."""
    return np.array([[1.0, dt, dt * dt / 2.0], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])


def independent_q(q, dt, n=200):
    """Q = q * integral_0^dt phi(s) phi(s)^T ds with phi(s) = [s^2/2, s, 1] (white jerk), by Simpson's rule."""
    s = np.linspace(0.0, dt, n + 1)
    phi = np.stack([s * s / 2.0, s, np.ones_like(s)], axis=1)
    w = np.ones(n + 1)
    w[1:-1:2], w[2:-1:2] = 4.0, 2.0
    return q * np.einsum("k,ki,kj->ij", w * dt / (3.0 * n), phi, phi)


def consistency(seed, q_factor=1.0, r_factor=1.0, n=3000, skip=100):
    """Truth drawn from the independent F and Q; returns mean NIS (expect 2) and mean NEES (expect 6)."""
    rng = np.random.default_rng(seed)
    ts = frame_times(rng, n)
    x = np.array([[640.0, 100.0, 0.0], [360.0, -50.0, 0.0]])
    tr = K.TargetTracker(make_cfg(jerk_psd=Q_PSD * q_factor, meas_var=NOISE_PX ** 2 * r_factor, gate_chi2=None))
    nis, nees = [], []
    for k, t in enumerate(ts):
        if k:
            dt = t - ts[k - 1]
            F, C = independent_f(dt), np.linalg.cholesky(independent_q(Q_PSD, dt))
            x = np.array([F @ xi + C @ rng.standard_normal(3) for xi in x])
        s = tr.step(t, x[:, 0] + rng.normal(0.0, NOISE_PX, 2))
        if k >= skip:
            xe, P = tr.posterior()
            e = x - xe
            nis.append(s.nis)
            nees.append(sum(e[i] @ np.linalg.solve(P[i], e[i]) for i in range(2)))
    note(tr)
    return float(np.mean(nis)), float(np.mean(nees))


def consistent(nis, nees):
    return 1.8 <= nis <= 2.2 and 5.4 <= nees <= 6.6


def cv_run(seed, noise=NOISE_PX, drop=DROP, nominal_time=False, n=600, skip=60):
    """Constant-velocity target; prediction to capture time + L vs the truth there."""
    rng = np.random.default_rng(seed)
    ts = frame_times(rng, n, drop=drop)
    p0, v = np.array([300.0, 400.0]), np.array([300.0, -120.0])
    tr = K.TargetTracker(make_cfg(meas_var=noise ** 2))
    err, err0 = [], []
    for k, t in enumerate(ts):
        t_filter = ts[0] + k / FPS if nominal_time else t
        tr.step(t_filter, p0 + v * (t - ts[0]) + rng.normal(0.0, noise, 2))
        if k >= skip:
            truth = p0 + v * (t + L_S - ts[0])
            err.append(np.array(tr.predict_at(t_filter + L_S).pos) - truth)
            err0.append(np.array(tr.state.estimate.pos) - truth)            # no latency compensation
            SEEN["positions"].add(tuple(np.round(tr.state.estimate.pos, 1)))
    note(tr)
    u = v / np.linalg.norm(v)
    err, err0 = np.array(err), np.array(err0)
    return {"rms": math.sqrt(np.mean(np.sum(err ** 2, 1))), "bias": float(np.mean(err @ u)),
            "rms0": math.sqrt(np.mean(np.sum(err0 ** 2, 1))), "bias0": float(np.mean(err0 @ u)),
            "vl": float(np.linalg.norm(v) * L_S)}


def test_model_matrices_match_independent_forms():
    for dt in (1 / 120, 1 / 60, 2 / 60, 0.25):
        assert np.allclose(K.transition(dt), independent_f(dt), rtol=0, atol=1e-12), dt
        assert np.allclose(K.white_jerk_q(Q_PSD, dt), independent_q(Q_PSD, dt), rtol=1e-9, atol=0), dt
    wrong = K.white_jerk_q(Q_PSD, 1 / 60).copy()
    wrong[0, 0] *= 10                                                    # positive control: d5/2 instead of d5/20
    assert not np.allclose(wrong, independent_q(Q_PSD, 1 / 60), rtol=1e-9, atol=0)
    SEEN["controls"].add("wrong_q_matrix")


def test_constant_acceleration_prediction_matches_the_closed_form():
    p0, v, a = np.array([300.0, 400.0]), np.array([120.0, -80.0]), np.array([400.0, -250.0])
    truth = lambda t: p0 + v * t + a * t * t / 2.0                     # noqa: E731
    tr = K.TargetTracker(make_cfg(jerk_psd=1.0, meas_var=1e-6))
    rng = np.random.default_rng(2)
    for k in range(120):
        tr.step(1000.0 + k / FPS, truth(k / FPS) + rng.normal(0.0, 1e-3, 2))
    t_last = 119 / FPS
    err = float(np.linalg.norm(np.array(tr.predict_at(1000.0 + t_last + L_S).pos) - truth(t_last + L_S)))
    est = tr.state.estimate
    no_acc = np.array(est.pos) + np.array(est.vel) * L_S                 # positive control: drop a L^2 / 2
    err_no_acc = float(np.linalg.norm(no_acc - truth(t_last + L_S)))
    assert err < 0.05 and np.allclose(est.acc, a, atol=1.0), (err, est.acc)
    assert err_no_acc > 1.0, err_no_acc
    SEEN["controls"].add("no_acceleration_term")
    print(f"    a = (400, -250) px/s^2: prediction error {err:.4f} px at L = {L_S * 1e3:.0f} ms, "
          f"acceleration estimate ({est.acc[0]:.1f}, {est.acc[1]:.1f}); without a L^2/2: {err_no_acc:.2f} px")


def test_filter_is_consistent_on_its_own_model():
    runs = [consistency(seed) for seed in range(3)]
    for nis, nees in runs:
        assert consistent(nis, nees), runs
    controls = {"R/10": consistency(0, r_factor=0.1), "Rx10": consistency(0, r_factor=10.0),
                "Qx100": consistency(0, q_factor=100.0), "Q/100": consistency(0, q_factor=0.01)}
    for name, (nis, nees) in controls.items():
        assert not consistent(nis, nees), (name, nis, nees)              # positive controls
        SEEN["controls"].add(name)
    print("    NIS / NEES (expect 2 / 6): " + ", ".join(f"{a:.2f} / {b:.2f}" for a, b in runs)
          + "; wrong models: " + ", ".join(f"{k} {a:.2f} / {b:.2f}" for k, (a, b) in controls.items()))


def test_constant_velocity_prediction_does_not_lag():
    r = cv_run(0)
    assert abs(r["bias"]) < 0.1 * r["vl"], r                             # 09 stage 4 criterion
    assert r["rms"] < 2.0, r
    assert not abs(r["bias0"]) < 0.1 * r["vl"], r                        # positive control: no compensation
    SEEN["controls"].add("no_compensation")
    print(f"    L = {L_S * 1e3:.0f} ms, |v|L = {r['vl']:.1f} px: along-track bias {r['bias']:+.3f} px, "
          f"RMS {r['rms']:.3f} px (no compensation: bias {r['bias0']:+.2f} px, RMS {r['rms0']:.2f} px)")


def test_replicated_seeds_and_a_noisier_control_run():
    rms = np.array([cv_run(seed)["rms"] for seed in range(5)])
    mean, sd = rms.mean(), rms.std(ddof=1)
    assert sd > 0 and len(set(np.round(rms, 6))) == 5, rms               # seeds really change the run
    noisy = cv_run(0, noise=10 * NOISE_PX)["rms"]
    assert noisy > mean + 3 * sd, (noisy, mean, sd)                      # positive control
    SEEN["controls"].add("noisy_replicate")
    print(f"    prediction RMS over 5 seeds {mean:.3f} +- {sd:.3f} px; 10x noise control {noisy:.2f} px")


def test_capture_times_not_nominal_frame_times():
    good = [cv_run(seed, drop=0.10)["rms"] for seed in range(3)]
    bad = [cv_run(seed, drop=0.10, nominal_time=True)["rms"] for seed in range(3)]
    assert max(good) < 2.0 and min(bad) > 10 * max(good), (good, bad)
    SEEN["controls"].add("nominal_time")
    print(f"    10 % dropped frames: capture times RMS {max(good):.2f} px max, "
          f"nominal frame times {min(bad):.1f} px min")


def outlier_run(gate):
    rng = np.random.default_rng(7)
    p0, v = np.array([300.0, 400.0]), np.array([300.0, -120.0])
    ts = 1000.0 + np.arange(120) / FPS
    zs = [p0 + v * (t - ts[0]) + rng.normal(0.0, NOISE_PX, 2) for t in ts]
    out = {}
    for name, bump in (("clean", 0.0), ("outlier", 40.0)):
        tr = K.TargetTracker(make_cfg(gate_chi2=gate))
        for k, (t, z) in enumerate(zip(ts, zs)):
            s = tr.step(t, z + np.array([bump, 0.0]) if k == 90 else z)
            if k == 90:
                out[name] = (np.array(s.estimate.pos), s.accepted, s.nis, s.consecutive_hits)
        note(tr)
    return out


def test_gate_rejects_an_outlier():
    g = outlier_run(K.GATE_CHI2_2DOF_999)
    shift = float(np.linalg.norm(g["outlier"][0] - g["clean"][0]))
    assert g["clean"][1] is True and g["outlier"][1] is False and g["outlier"][3] == 0, g
    assert shift < 0.5, shift
    n = outlier_run(None)
    shift_n = float(np.linalg.norm(n["outlier"][0] - n["clean"][0]))
    assert n["outlier"][1] is True and shift_n > 5.0, (n, shift_n)        # positive control
    SEEN["controls"].add("no_gate")
    print(f"    40 px outlier: NIS {g['outlier'][2]:.0f} > {K.GATE_CHI2_2DOF_999:.1f} rejected, estimate moved "
          f"{shift:.2f} px (no gate: {shift_n:.1f} px)")


def test_short_occlusion_coasts_and_long_occlusion_loses_the_track():
    rng = np.random.default_rng(3)
    p0, v = np.array([300.0, 400.0]), np.array([300.0, -120.0])
    tr = K.TargetTracker(make_cfg(max_coast_s=0.21))
    gap_a, gap_b = range(120, 129), range(240, 276)            # 0.15 s (< 0.21 s) and 0.60 s
    states = {}
    for k in range(320):
        t = 1000.0 + k / FPS
        z = None if (k in gap_a or k in gap_b) else p0 + v * (k / FPS) + rng.normal(0.0, NOISE_PX, 2)
        states[k] = tr.step(t, z)
        if states[k].status == K.COASTING:
            SEEN["coasting"] += 1
    assert all(states[k].status == K.COASTING and states[k].consecutive_hits == 0 for k in gap_a)
    end_err = float(np.linalg.norm(np.array(states[128].estimate.pos) - (p0 + v * 128 / FPS)))
    assert end_err < 1.5, end_err
    assert states[129].accepted is True and states[129].status == K.TRACKING and states[129].consecutive_hits == 1
    first_lost = min(k for k in gap_b if states[k].status == K.LOST)
    assert first_lost == 252, first_lost                       # 13 frames (0.217 s) after the last hit (k = 239)
    assert all(states[k].status == K.COASTING for k in range(240, 252))
    assert all(states[k].status == K.LOST and states[k].estimate is None for k in range(252, 276))
    assert tr.stats["tracks_lost"] == 1
    assert states[276].status == K.TRACKING and states[276].consecutive_hits == 1 and tr.stats["tracks_started"] == 2
    note(tr)
    print(f"    0.15 s gap: coasted, error at its end {end_err:.2f} px; 0.60 s gap: lost at "
          f"{(first_lost - 239) / FPS * 1e3:.0f} ms, new track on the next detection")


def test_target_jump_restarts_the_track():
    rng = np.random.default_rng(5)
    p0, v = np.array([300.0, 400.0]), np.array([300.0, -120.0])
    tr = K.TargetTracker(make_cfg(max_coast_s=0.21))
    rejected_after_jump = 0
    for k in range(200):
        truth = p0 + v * (k / FPS) + (np.array([200.0, 0.0]) if k >= 120 else 0.0)
        s = tr.step(1000.0 + k / FPS, truth + rng.normal(0.0, NOISE_PX, 2))
        rejected_after_jump += k >= 120 and s.accepted is False
    err = float(np.linalg.norm(np.array(s.estimate.pos) - truth))
    assert rejected_after_jump == 12 and tr.stats["tracks_started"] == 2, (rejected_after_jump, tr.stats)
    assert err < 1.5, err
    note(tr)
    print(f"    200 px jump: {rejected_after_jump} detections rejected, then a new track; error 1.1 s later {err:.2f} px")


def circle_run(q):
    rng = np.random.default_rng(11)
    ts = frame_times(rng, 600)
    centre, radius, w = np.array([640.0, 360.0]), 100.0, 2 * math.pi / 2.0   # like the mover's circle demo
    path = lambda t: centre + radius * np.array([math.cos(w * (t - ts[0])), math.sin(w * (t - ts[0]))])  # noqa: E731
    tr = K.TargetTracker(make_cfg(jerk_psd=q))
    e, e0 = [], []
    for k, t in enumerate(ts):
        tr.step(t, path(t) + rng.normal(0.0, NOISE_PX, 2))
        if k >= 60:
            e.append(np.linalg.norm(np.array(tr.predict_at(t + L_S).pos) - path(t + L_S)))
            e0.append(np.linalg.norm(np.array(tr.state.estimate.pos) - path(t + L_S)))
    note(tr)
    return math.sqrt(np.mean(np.square(e))), math.sqrt(np.mean(np.square(e0))), tr.stats["rejected"]


def test_circular_target_needs_a_large_enough_q():
    # Circle r = 100 px, 2 s period: jerk r*w^3 = 3100 px/s^3. q = 1e4 (enough for the straight line)
    # makes the filter overconfident and the gate throws real detections away (q sweep, 2026-12-02).
    rms, rms0, rejected = circle_run(1e6)
    assert rms < 0.25 * rms0 and rejected <= 5, (rms, rms0, rejected)
    SEEN["controls"].add("circle_no_compensation")
    rms_s, _, rejected_s = circle_run(1e4)
    assert rejected_s > 100 and rms_s > 2 * rms, (rms_s, rejected_s)    # positive control: q too small
    SEEN["controls"].add("circle_small_q")
    print(f"    circle r = 100 px, 2 s: q 1e6 prediction RMS {rms:.2f} px, {rejected} rejected (no compensation "
          f"{rms0:.1f} px); q 1e4: {rms_s:.1f} px, {rejected_s} of 540 detections rejected by the gate")


def test_rejects_bad_settings_and_inputs():
    bad_cfgs = [dict(jerk_psd=0), dict(jerk_psd=-1.0), dict(jerk_psd=math.nan), dict(jerk_psd=math.inf),
                dict(jerk_psd=True), dict(jerk_psd=None), dict(jerk_psd="1"), dict(meas_var=0.0),
                dict(meas_var=-0.25), dict(init_vel_std=-1.0), dict(init_acc_std=math.nan),
                dict(gate_chi2=0.0), dict(gate_chi2=-3.0), dict(gate_chi2=math.nan),
                dict(max_coast_s=0.0), dict(max_coast_s=math.inf)]
    for change in bad_cfgs:
        try:
            make_cfg(**change)
            raise AssertionError(f"{change} accepted")
        except ValueError:
            pass
    tr = K.TargetTracker(make_cfg())
    assert tr.step(1000.0, (1.0, 2.0)).status == K.TRACKING                 # a valid input still works
    bad_steps = [(math.nan, (1.0, 2.0)), (1000.0, (1.0, 2.0)), (999.0, (1.0, 2.0)), (1001.0, (1.0, 2.0, 3.0)),
                 (1001.0, (math.nan, 2.0)), (1001.0, "ab"), (True, (1.0, 2.0))]
    for t, z in bad_steps:
        try:
            tr.step(t, z)
            raise AssertionError(f"step({t!r}, {z!r}) accepted")
        except ValueError:
            pass
    assert tr.stats["steps"] == 1, tr.stats                                 # rejected calls changed nothing
    for t in (999.0, math.inf):
        try:
            tr.predict_at(t)
            raise AssertionError(f"predict_at({t!r}) accepted")
        except ValueError:
            pass
    try:
        K.TargetTracker({"jerk_psd": 1.0})
        raise AssertionError("a dict accepted as the config")
    except TypeError:
        pass
    assert K.TargetTracker(make_cfg()).predict_at(1000.0) is None          # no track yet


def test_zz_preconditions():
    assert SEEN["steps"] > 0 and SEEN["accepted"] > 0 and SEEN["rejected"] > 0, SEEN
    assert SEEN["coasting"] > 0 and SEEN["lost"] > 0 and len(SEEN["positions"]) > 1, SEEN
    assert SEEN["controls"] == CONTROLS, CONTROLS - SEEN["controls"]
    print(f"    steps {SEEN['steps']}, accepted {SEEN['accepted']}, rejected {SEEN['rejected']}, "
          f"coasting {SEEN['coasting']}, tracks lost {SEEN['lost']}, positive controls {len(SEEN['controls'])}")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:                            # report every test, then exit 1
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed or not tests else 0)
