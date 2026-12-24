use std::fmt::Debug;

use fast_arma::{Fit, arma};

use simba::simd::SimdBool;
use simba::simd::f64x2;
use simba::simd::{SimdComplexField, SimdPartialOrd, SimdRealField, SimdValue};

mod common;
use common::{fixture_dir, load_testcases, zip_simd};

// `body[k].phi`/`body[k].theta` are the exact CSS fits `generate.py` computed
// for the window starting at observation `k`, so they can be matched tightly.
const COLD_PARAM_TOLERANCE: f64 = 1e-6;
const WARM_PARAM_TOLERANCE: f64 = 1e-5;
const DBIC_TOLERANCE: f64 = 1e-6;
const COLD_START_ITER: usize = 30;
const WARM_START_ITER: usize = 5;

fn is_close<T>(expected: T, got: T, tol: f64)
where
    T: SimdValue<Element = f64> + Copy,
{
    for lane in 0..T::LANES {
        let expected = expected.extract(lane);
        let got = got.extract(lane);
        let diff = (expected - got).abs();
        assert!(
            diff <= tol,
            "lane {lane}: expected={expected}, got={got}, diff={diff}",
        );
    }
}

fn dyn_arma<const P: usize, const Q: usize, T>(
    obs: &[T],
    max_iter: usize,
) -> (Box<[T]>, Box<[T]>, Fit<T>)
where
    T: SimdRealField + Copy + Debug,
    T::SimdBool: SimdValue<Element = bool> + Debug,
{
    let mut phi = [T::zero(); P];
    let mut theta = [T::zero(); Q];
    let fit = arma(obs, &mut phi, &mut theta, 1e-3, max_iter).expect("success");

    (
        phi.to_vec().into_boxed_slice(),
        theta.to_vec().into_boxed_slice(),
        fit,
    )
}

/// Like [`dyn_arma`] but keeps `phi`/`theta` between calls so a window can warm
/// start from the previous one, exactly as `generate.py` does.
fn dyn_arma_warm<T, const P: usize, const Q: usize>(
    obs: &[T],
    phi: &mut [T],
    theta: &mut [T],
    max_iter: usize,
) -> Fit<T>
where
    T: SimdRealField + Copy + Debug,
    T::SimdBool: SimdValue<Element = bool> + Debug,
{
    arma::<_, P, Q>(
        obs,
        phi.try_into().expect("phi order"),
        theta.try_into().expect("theta order"),
        1e-3,
        max_iter,
    )
    .expect("success")
}

#[test]
fn f64x1() {
    for fix in load_testcases(&fixture_dir()) {
        let obs = fix.obs();
        let dbic = fix.dbic();
        let win_sz = fix.win_sz();
        // Exact CSS reference for the first window.
        let expected_phi = &fix.body[0].phi;
        let expected_theta = &fix.body[0].theta;

        let (phi, theta, fit) = match fix.order() {
            (1, 0) => dyn_arma::<1, 0, _>(&obs[..win_sz], COLD_START_ITER),
            (0, 1) => dyn_arma::<0, 1, _>(&obs[..win_sz], COLD_START_ITER),
            (1, 1) => dyn_arma::<1, 1, _>(&obs[..win_sz], COLD_START_ITER),
            (1, 2) => dyn_arma::<1, 2, _>(&obs[..win_sz], COLD_START_ITER),
            (2, 1) => dyn_arma::<2, 1, _>(&obs[..win_sz], COLD_START_ITER),
            (2, 2) => dyn_arma::<2, 2, _>(&obs[..win_sz], COLD_START_ITER),
            _ => panic!(),
        };

        assert!(fit.converged.all());

        assert_eq!(expected_phi.len(), phi.len());
        for (expected, got) in expected_phi.iter().zip(phi.iter()) {
            is_close(*expected, *got, COLD_PARAM_TOLERANCE);
        }
        assert_eq!(expected_theta.len(), theta.len());
        for (expected, got) in expected_theta.iter().zip(theta.iter()) {
            is_close(*expected, *got, COLD_PARAM_TOLERANCE);
        }
        assert!((dbic[0] - fit.delta_bic()).abs() < DBIC_TOLERANCE);
    }
}

#[test]
fn simd_f64x2() {
    let mut cases = load_testcases(&fixture_dir());
    cases.sort_by_key(|f| f.order());

    for pair in cases.chunks_exact(2) {
        let (a, b) = (&pair[0], &pair[1]);

        if a.order() != b.order() {
            continue;
        }

        assert_eq!(a.body.len(), b.body.len());
        assert_eq!(a.win_sz(), b.win_sz());

        let obs = zip_simd(&a.obs(), &b.obs());
        // Exact CSS reference for the first window of each case.
        let expected_phi = zip_simd(&a.body[0].phi, &b.body[0].phi);
        let expected_theta = zip_simd(&a.body[0].theta, &b.body[0].theta);
        let expected_dbic = zip_simd(&a.dbic(), &b.dbic());
        let win_sz = a.win_sz();

        let (phi, theta, fit) = match a.order() {
            (1, 0) => dyn_arma::<1, 0, _>(&obs[..win_sz], COLD_START_ITER),
            (0, 1) => dyn_arma::<0, 1, _>(&obs[..win_sz], COLD_START_ITER),
            (1, 1) => dyn_arma::<1, 1, _>(&obs[..win_sz], COLD_START_ITER),
            (1, 2) => dyn_arma::<1, 2, _>(&obs[..win_sz], COLD_START_ITER),
            (2, 1) => dyn_arma::<2, 1, _>(&obs[..win_sz], COLD_START_ITER),
            (2, 2) => dyn_arma::<2, 2, _>(&obs[..win_sz], COLD_START_ITER),
            _ => panic!(),
        };

        assert!(fit.converged.all());

        assert_eq!(expected_phi.len(), phi.len());
        for (expected, got) in expected_phi.into_iter().zip(phi) {
            is_close(expected, got, COLD_PARAM_TOLERANCE);
        }
        assert_eq!(expected_theta.len(), theta.len());
        for (expected, got) in expected_theta.into_iter().zip(theta) {
            is_close(expected, got, COLD_PARAM_TOLERANCE);
        }

        let d = (expected_dbic[0] - fit.delta_bic()).simd_abs();
        println!("{:?}", d);
        assert!(d.simd_lt(f64x2::splat(DBIC_TOLERANCE)).all());
    }
}

#[test]
fn simd_f64x2_warm() {
    let mut cases = load_testcases(&fixture_dir());
    cases.sort_by_key(|f| f.order());

    for pair in cases.chunks_exact(2) {
        let (a, b) = (&pair[0], &pair[1]);

        if a.order() != b.order() || a.order() != (1, 1) {
            continue;
        }

        assert_eq!(a.win_sz(), b.win_sz());
        assert_eq!(a.body.len(), b.body.len());

        let obs = zip_simd(&a.obs(), &b.obs());
        let expected_dbic = zip_simd(&a.dbic(), &b.dbic());
        let win_sz = a.win_sz();

        let mut phi = [f64x2::splat(0.0); 1];
        let mut theta = [f64x2::splat(0.0); 1];

        // cold: exact reference for the first window
        let fit = arma::<_, 1, 1>(&obs[..win_sz], &mut phi, &mut theta, 1e-3, COLD_START_ITER)
            .expect("success");
        assert!(fit.converged.all());

        let expected_phi = zip_simd(&a.body[0].phi, &b.body[0].phi);
        let expected_theta = zip_simd(&a.body[0].theta, &b.body[0].theta);
        assert_eq!(expected_phi.len(), phi.len());
        for (expected, got) in expected_phi.into_iter().zip(phi) {
            is_close(expected, got, COLD_PARAM_TOLERANCE);
        }
        assert_eq!(expected_theta.len(), theta.len());
        for (expected, got) in expected_theta.into_iter().zip(theta) {
            is_close(expected, got, COLD_PARAM_TOLERANCE);
        }

        // warm: exact reference for each subsequent window
        for i in 1..=10 {
            let win = &obs[i..(i + win_sz)];

            let fit =
                arma::<_, 1, 1>(win, &mut phi, &mut theta, 1e-3, WARM_START_ITER).expect("success");

            let d = (expected_dbic[i] - fit.delta_bic()).simd_abs();
            assert!(d.simd_lt(f64x2::splat(DBIC_TOLERANCE)).all());

            let expected_phi = zip_simd(&a.body[i].phi, &b.body[i].phi);
            let expected_theta = zip_simd(&a.body[i].theta, &b.body[i].theta);
            assert_eq!(expected_phi.len(), phi.len());
            for (expected, got) in expected_phi.into_iter().zip(phi) {
                is_close(expected, got, WARM_PARAM_TOLERANCE);
            }
            assert_eq!(expected_theta.len(), theta.len());
            for (expected, got) in expected_theta.into_iter().zip(theta) {
                is_close(expected, got, WARM_PARAM_TOLERANCE);
            }
        }
    }
}

/// Clean (2, 1) fixtures need more warm-start iterations than the 5 used for
/// the (1, 1) clean warm test; this pins that down.
#[test]
fn clean_warm_21() {
    for fix in load_testcases(&fixture_dir()) {
        if fix.order() != (2, 1) {
            continue;
        }
        let obs = fix.obs();
        let win_sz = fix.win_sz();
        let mut phi = vec![0.0f64; 2].into_boxed_slice();
        let mut theta = vec![0.0f64; 1].into_boxed_slice();

        for i in 0..fix.body.len().min(11) {
            let row = &fix.body[i];
            if row.phi.is_empty() {
                continue;
            }
            let iters = if i == 0 { COLD_START_ITER } else { 50 };
            let _fit = dyn_arma_warm::<_, 2, 1>(&obs[i..i + win_sz], &mut phi, &mut theta, iters);

            let tol = if i == 0 {
                COLD_PARAM_TOLERANCE
            } else {
                WARM_PARAM_TOLERANCE
            };
            for (k, (expected, got)) in row.phi.iter().zip(phi.iter()).enumerate() {
                assert!(
                    (expected - got).abs() <= tol,
                    "window {i} phi[{k}]: expected={expected}, got={got}",
                );
            }
            for (k, (expected, got)) in row.theta.iter().zip(theta.iter()).enumerate() {
                assert!(
                    (expected - got).abs() <= tol,
                    "window {i} theta[{k}]: expected={expected}, got={got}",
                );
            }
        }
    }
}

/// Fits the NaN fixtures (leading prefixes and interior gaps) and checks every
/// window against the CSS reference `generate.py` computed with the same
/// missing-data rule.
#[test]
fn nan_f64x1() {
    let dir = fixture_dir().join("nan");
    if !dir.is_dir() {
        return;
    }

    for (ci, fix) in load_testcases(&dir).into_iter().enumerate() {
        let obs = fix.obs();
        let win_sz = fix.win_sz();
        let (p, q) = fix.order();

        let mut phi = vec![0.0f64; p].into_boxed_slice();
        let mut theta = vec![0.0f64; q].into_boxed_slice();

        for i in 0..fix.body.len() {
            let row = &fix.body[i];
            if row.phi.is_empty() {
                continue;
            }

            let win = &obs[i..i + win_sz];
            // The first window is cold; the rest warm start. (2, 1) needs more
            // than the 5 iterations the clean (1, 1) warm test uses.
            let iters = if i == 0 { COLD_START_ITER } else { 50 };
            let fit = match (p, q) {
                (0, 1) => dyn_arma_warm::<_, 0, 1>(win, &mut phi, &mut theta, iters),
                (1, 0) => dyn_arma_warm::<_, 1, 0>(win, &mut phi, &mut theta, iters),
                (1, 1) => dyn_arma_warm::<_, 1, 1>(win, &mut phi, &mut theta, iters),
                (1, 2) => dyn_arma_warm::<_, 1, 2>(win, &mut phi, &mut theta, iters),
                (2, 1) => dyn_arma_warm::<_, 2, 1>(win, &mut phi, &mut theta, iters),
                (2, 2) => dyn_arma_warm::<_, 2, 2>(win, &mut phi, &mut theta, iters),
                _ => panic!("unsupported order ({p}, {q})"),
            };

            let tol = if i == 0 {
                COLD_PARAM_TOLERANCE
            } else {
                WARM_PARAM_TOLERANCE
            };
            for (k, (expected, got)) in row.phi.iter().zip(phi.iter()).enumerate() {
                assert!(
                    (expected - got).abs() <= tol,
                    "case {ci} ({p},{q}) window {i} phi[{k}]: expected={expected}, got={got}",
                );
            }
            for (k, (expected, got)) in row.theta.iter().zip(theta.iter()).enumerate() {
                assert!(
                    (expected - got).abs() <= tol,
                    "case {ci} ({p},{q}) window {i} theta[{k}]: expected={expected}, got={got}",
                );
            }
            if let Some(d) = row.dbic {
                let got = fit.delta_bic();
                assert!(
                    (d - got).abs() < DBIC_TOLERANCE,
                    "window {i}: dbic expected={d}, got={got}",
                );
            }
        }
    }
}
