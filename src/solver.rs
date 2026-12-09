//! Sparse direct solver based on the supernodal factorizations of faer.
//!
//! The phases follow the Newton-Raphson iterations of the finite element method:
//!
//! 1. **Analysis** (`Solver::new`): fill-reducing ordering and symbolic factorization
//!    of the sparsity pattern, once per pattern (all iterations and substeps).
//! 2. **Factorization** (`Solver::factorize`): numeric factorization for new values.
//! 3. **Solve** (`Solver::solve`): triangular solves with iterative refinement in
//!    double precision and the normwise backward error.

use crate::ordering;
use dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::ldlt::factor::LdltRegularization;
use faer::linalg::cholesky::llt::factor::LltRegularization;
use faer::perm::PermRef;
use faer::sparse::linalg::cholesky::{
    factorize_symbolic_cholesky, CholeskySymbolicParams, IntranodeLbltRef, LdltRef, LltRef,
    SymbolicCholesky, SymmetricOrdering,
};
use faer::sparse::linalg::lu::{
    factorize_symbolic_lu, LuRef, LuSymbolicParams, NumericLu, SymbolicLu,
};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::traits::ComplexField;
use faer::{Conj, MatMut, Par, Side};

/// The type of the factorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Cholesky `L L^T` (symmetric positive definite)
    Llt,
    /// `L D L^T` without pivoting, with static pivoting of tiny pivots (symmetric)
    Ldlt,
    /// `L B L^T` with Bunch-Kaufman pivoting inside the supernodes (symmetric indefinite)
    Lblt,
    /// `L U` with partial pivoting (non-symmetric)
    Lu,
}

impl Kind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "llt" | "cholesky" => Ok(Kind::Llt),
            "ldlt" => Ok(Kind::Ldlt),
            "lblt" => Ok(Kind::Lblt),
            "lu" => Ok(Kind::Lu),
            _ => Err(format!(
                "unknown factorization '{s}' (llt, ldlt, lblt or lu)"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Llt => "llt",
            Kind::Ldlt => "ldlt",
            Kind::Lblt => "lblt",
            Kind::Lu => "lu",
        }
    }
}

/// The fill-reducing ordering of the rows/columns (symmetric kinds; LU uses COLAMD).
#[derive(Clone, Debug)]
pub enum Ordering {
    /// Approximate minimum degree
    Amd,
    /// Nested dissection by METIS (`METIS_NodeND`). Vertices with a degree above
    /// `0.1 * pfactor * average degree` (e.g. the center point of a multi-point
    /// constraint) are ordered last; `pfactor = 0` disables this.
    Metis { pfactor: i32 },
    /// The natural ordering, i.e. no reordering
    Natural,
    /// A user-defined permutation `perm[new] = old`
    Custom(Vec<usize>),
}

/// A floating-point type of the factorization.
pub trait Scalar: ComplexField<Real = Self> + Copy + PartialOrd + Send + Sync + 'static {
    fn from_f64(x: f64) -> Self;
    fn to_f64(self) -> f64;
}

impl Scalar for f64 {
    fn from_f64(x: f64) -> Self {
        x
    }
    fn to_f64(self) -> f64 {
        self
    }
}

impl Scalar for f32 {
    fn from_f64(x: f64) -> Self {
        x as f32
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
}

/// The numeric factorization of one precision.
struct Factor<T: Scalar> {
    kind: Kind,
    chol: Option<SymbolicCholesky<usize>>,
    lu_symbolic: Option<SymbolicLu<usize>>,
    lu_numeric: NumericLu<usize, T>,
    l_values: Vec<T>,
    subdiag: Vec<T>,
    perm_fwd: Vec<usize>,
    perm_inv: Vec<usize>,
    values: Vec<T>,
    rhs: Vec<T>,
    factorize_req: StackReq,
    solve_req: StackReq,
    factorized: bool,
}

fn buffer(req: StackReq) -> Result<MemBuffer, String> {
    MemBuffer::try_new(req).map_err(|_| "out of memory (workspace)".to_string())
}

impl<T: Scalar> Factor<T> {
    fn analyze(
        kind: Kind,
        pattern: SymbolicSparseColMatRef<'_, usize>,
        ordering: &Ordering,
        par: Par,
    ) -> Result<Self, String> {
        let n = pattern.nrows();
        let (chol, lu_symbolic, factorize_req, solve_req) = match kind {
            Kind::Lu => {
                let symbolic = factorize_symbolic_lu(pattern, LuSymbolicParams::default())
                    .map_err(|e| format!("symbolic LU failed: {e:?}"))?;
                let f = symbolic.factorize_numeric_lu_scratch::<T>(par, Default::default());
                let s = symbolic.solve_in_place_scratch::<T>(1, par);
                (None, Some(symbolic), f, s)
            }
            _ => {
                let fwd: Vec<usize>;
                let ord = match ordering {
                    Ordering::Amd => None,
                    Ordering::Natural => Some(None),
                    Ordering::Metis { pfactor } => {
                        fwd = ordering::metis_nested_dissection(pattern, *pfactor)?;
                        Some(Some(fwd))
                    }
                    Ordering::Custom(p) => Some(Some(p.clone())),
                };
                let inverse;
                let symmetric_ordering = match &ord {
                    None => SymmetricOrdering::Amd,
                    Some(None) => SymmetricOrdering::Identity,
                    Some(Some(fwd)) => {
                        if fwd.len() != n {
                            return Err("the ordering does not match the matrix".into());
                        }
                        inverse = ordering::invert_permutation(fwd)?;
                        SymmetricOrdering::Custom(PermRef::new_checked(fwd, &inverse, n))
                    }
                };
                let symbolic = factorize_symbolic_cholesky(
                    pattern,
                    Side::Lower,
                    symmetric_ordering,
                    CholeskySymbolicParams::default(),
                )
                .map_err(|e| format!("symbolic Cholesky failed: {e:?}"))?;
                let f = match kind {
                    Kind::Llt => {
                        symbolic.factorize_numeric_llt_scratch::<T>(par, Default::default())
                    }
                    Kind::Ldlt => {
                        symbolic.factorize_numeric_ldlt_scratch::<T>(par, Default::default())
                    }
                    _ => symbolic
                        .factorize_numeric_intranode_lblt_scratch::<T>(par, Default::default()),
                };
                let s = symbolic.solve_in_place_scratch::<T>(1, par);
                (Some(symbolic), None, f, s)
            }
        };
        let len_val = chol.as_ref().map(|c| c.len_val()).unwrap_or(0);
        let k = if kind == Kind::Lblt { n } else { 0 };
        Ok(Self {
            kind,
            chol,
            lu_symbolic,
            lu_numeric: NumericLu::new(),
            l_values: vec![T::from_f64(0.0); len_val],
            subdiag: vec![T::from_f64(0.0); k],
            perm_fwd: vec![0; k],
            perm_inv: vec![0; k],
            values: Vec::with_capacity(pattern.row_idx().len()),
            rhs: vec![T::from_f64(0.0); n],
            factorize_req,
            solve_req,
            factorized: false,
        })
    }

    fn factorize(
        &mut self,
        pattern: SymbolicSparseColMatRef<'_, usize>,
        values: &[f64],
        perturbation: f64,
        par: Par,
    ) -> Result<(), String> {
        self.factorized = false;
        self.values.clear();
        self.values.extend(values.iter().map(|&v| T::from_f64(v)));
        let a = SparseColMatRef::new(pattern, &self.values);
        let mut mem = buffer(self.factorize_req)?;
        let stack = MemStack::new(&mut mem);
        match self.kind {
            Kind::Llt => {
                self.chol
                    .as_ref()
                    .unwrap()
                    .factorize_numeric_llt(
                        &mut self.l_values,
                        a,
                        Side::Lower,
                        LltRegularization {
                            dynamic_regularization_delta: T::from_f64(0.0),
                            dynamic_regularization_epsilon: T::from_f64(0.0),
                        },
                        par,
                        stack,
                        Default::default(),
                    )
                    .map_err(|e| format!("LLT failed (not positive definite?): {e:?}"))?;
            }
            Kind::Ldlt => {
                // static pivoting: a supernodal LDL^T with a fixed ordering cannot
                // interchange rows and columns across supernodes without invalidating
                // the (cached) symbolic factorization. Pivots below eps * max|a_ij| are
                // therefore replaced by +/- eps * max|a_ij|, i.e. a nearby matrix A + E
                // is factorized. The iterative refinement with the original matrix A
                // recovers the solution if A is nonsingular.
                let amax = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                let eps = T::from_f64(perturbation * amax);
                self.chol
                    .as_ref()
                    .unwrap()
                    .factorize_numeric_ldlt(
                        &mut self.l_values,
                        a,
                        Side::Lower,
                        LdltRegularization {
                            dynamic_regularization_signs: None,
                            dynamic_regularization_delta: eps,
                            dynamic_regularization_epsilon: eps,
                        },
                        par,
                        stack,
                        Default::default(),
                    )
                    .map_err(|e| format!("LDLT failed: {e:?}"))?;
            }
            Kind::Lblt => {
                self.chol
                    .as_ref()
                    .unwrap()
                    .factorize_numeric_intranode_lblt(
                        &mut self.l_values,
                        &mut self.subdiag,
                        &mut self.perm_fwd,
                        &mut self.perm_inv,
                        a,
                        Side::Lower,
                        par,
                        stack,
                        Default::default(),
                    );
            }
            Kind::Lu => {
                self.lu_symbolic
                    .as_ref()
                    .unwrap()
                    .factorize_numeric_lu(&mut self.lu_numeric, a, par, stack, Default::default())
                    .map_err(|e| format!("LU failed (singular?): {e:?}"))?;
            }
        }
        self.factorized = true;
        Ok(())
    }

    /// Solve `A x = b` in place (`x` holds `b` on input), in the precision `T`.
    fn solve_in_place(&mut self, x: &mut [f64], par: Par) -> Result<(), String> {
        let n = x.len();
        for (r, &v) in self.rhs.iter_mut().zip(x.iter()) {
            *r = T::from_f64(v);
        }
        let rhs = MatMut::from_column_major_slice_mut(&mut self.rhs[..], n, 1);
        let mut mem = buffer(self.solve_req)?;
        let stack = MemStack::new(&mut mem);
        match self.kind {
            Kind::Llt => LltRef::new(self.chol.as_ref().unwrap(), &self.l_values)
                .solve_in_place_with_conj(Conj::No, rhs, par, stack),
            Kind::Ldlt => LdltRef::new(self.chol.as_ref().unwrap(), &self.l_values)
                .solve_in_place_with_conj(Conj::No, rhs, par, stack),
            Kind::Lblt => IntranodeLbltRef::new(
                self.chol.as_ref().unwrap(),
                &self.l_values,
                &self.subdiag,
                PermRef::new_checked(&self.perm_fwd, &self.perm_inv, n),
            )
            .solve_in_place_with_conj(Conj::No, rhs, par, stack),
            Kind::Lu => LuRef::new_unchecked(self.lu_symbolic.as_ref().unwrap(), &self.lu_numeric)
                .solve_in_place_with_conj(Conj::No, rhs, par, stack),
        }
        for (v, r) in x.iter_mut().zip(self.rhs.iter()) {
            *v = r.to_f64();
        }
        Ok(())
    }
}

enum Inner {
    F64(Factor<f64>),
    F32(Factor<f32>),
}

/// The result of a solve.
#[derive(Clone, Debug)]
pub struct SolveInfo {
    /// normwise backward error `|b - A x| / (|A| |x| + |b|)` (max-norms)
    pub backward_error: f64,
    /// number of refinement steps
    pub refinement_steps: usize,
}

/// A sparse direct solver with a re-usable symbolic analysis.
pub struct Solver {
    n: usize,
    kind: Kind,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    a_values: Vec<f64>,
    a_norm_inf: f64,
    inner: Inner,
    par: Par,
    /// relative static pivot perturbation for LDLT, default sqrt(eps)
    pub perturbation: f64,
}

impl Solver {
    /// Analyze the sparsity pattern of a square matrix in CSC format. For the
    /// symmetric kinds, the full pattern (both triangles) is expected; only the lower
    /// triangle is used by the factorization (the full matrix by the refinement).
    pub fn new(
        n: usize,
        col_ptr: Vec<usize>,
        row_idx: Vec<usize>,
        kind: Kind,
        single_precision: bool,
        ordering: Ordering,
        threads: usize,
    ) -> Result<Self, String> {
        if col_ptr.len() != n + 1 || col_ptr[n] != row_idx.len() {
            return Err("invalid CSC structure (indptr/indices)".into());
        }
        if row_idx.iter().any(|&i| i >= n) {
            return Err("row index out of bounds".into());
        }
        let par = parallelism(threads);
        let pattern = SymbolicSparseColMatRef::new_unsorted_checked(n, n, &col_ptr, None, &row_idx);
        let inner = if single_precision {
            Inner::F32(Factor::analyze(kind, pattern, &ordering, par)?)
        } else {
            Inner::F64(Factor::analyze(kind, pattern, &ordering, par)?)
        };
        let eps = if single_precision {
            f32::EPSILON as f64
        } else {
            f64::EPSILON
        };
        Ok(Self {
            n,
            kind,
            col_ptr,
            row_idx,
            a_values: Vec::new(),
            a_norm_inf: 0.0,
            inner,
            par,
            perturbation: eps.sqrt(),
        })
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn kind(&self) -> Kind {
        self.kind
    }

    pub fn nnz(&self) -> usize {
        self.row_idx.len()
    }

    /// number of stored values of the factor L (symmetric kinds, 0 for LU)
    pub fn factor_nnz(&self) -> usize {
        match &self.inner {
            Inner::F64(f) => f.l_values.len(),
            Inner::F32(f) => f.l_values.len(),
        }
    }

    pub fn is_single_precision(&self) -> bool {
        matches!(self.inner, Inner::F32(_))
    }

    pub fn is_factorized(&self) -> bool {
        match &self.inner {
            Inner::F64(f) => f.factorized,
            Inner::F32(f) => f.factorized,
        }
    }

    /// Numeric factorization for new values on the analyzed pattern.
    pub fn factorize(&mut self, values: &[f64]) -> Result<(), String> {
        if values.len() != self.row_idx.len() {
            return Err(format!(
                "expected {} values (the analyzed pattern), got {}",
                self.row_idx.len(),
                values.len()
            ));
        }
        self.a_values.clear();
        self.a_values.extend_from_slice(values);
        // maximum absolute row sum (CSC: scatter by row index)
        let mut rowsum = vec![0.0_f64; self.n];
        for (&i, &v) in self.row_idx.iter().zip(values) {
            rowsum[i] += v.abs();
        }
        self.a_norm_inf = rowsum.iter().fold(0.0, |m: f64, &v| m.max(v));
        let pattern = SymbolicSparseColMatRef::new_unsorted_checked(
            self.n,
            self.n,
            &self.col_ptr,
            None,
            &self.row_idx,
        );
        let (pert, par) = (self.perturbation, self.par);
        match &mut self.inner {
            Inner::F64(f) => f.factorize(pattern, values, pert, par),
            Inner::F32(f) => f.factorize(pattern, values, pert, par),
        }
    }

    fn solve_raw(&mut self, x: &mut [f64]) -> Result<(), String> {
        let par = self.par;
        match &mut self.inner {
            Inner::F64(f) => f.solve_in_place(x, par),
            Inner::F32(f) => f.solve_in_place(x, par),
        }
    }

    /// r = b - A x (CSC, double precision)
    fn residual(&self, x: &[f64], b: &[f64], r: &mut [f64]) {
        r.copy_from_slice(b);
        for (j, &xj) in x.iter().enumerate() {
            if xj != 0.0 {
                for k in self.col_ptr[j]..self.col_ptr[j + 1] {
                    r[self.row_idx[k]] -= self.a_values[k] * xj;
                }
            }
        }
    }

    fn backward_error(&self, x: &[f64], b: &[f64], r: &[f64]) -> f64 {
        // a solution with NaN or infinite values (e.g. of a singular matrix)
        if !x.iter().chain(r.iter()).all(|v| v.is_finite()) {
            return f64::NAN;
        }
        let inf = |v: &[f64]| v.iter().fold(0.0_f64, |m, a| m.max(a.abs()));
        let den = self.a_norm_inf * inf(x) + inf(b);
        let num = inf(r);
        if den > 0.0 {
            num / den
        } else {
            num
        }
    }

    /// Solve `A x = b` with up to `max_refinement` steps of iterative refinement in
    /// double precision, until the backward error is below `tol`. The refinement stops
    /// if the backward error is not reduced by a factor of two.
    pub fn solve(
        &mut self,
        b: &[f64],
        max_refinement: usize,
        tol: f64,
    ) -> Result<(Vec<f64>, SolveInfo), String> {
        if b.len() != self.n {
            return Err("the right-hand side has the wrong length".into());
        }
        if !self.is_factorized() {
            return Err("the matrix is not factorized".into());
        }
        let mut x = b.to_vec();
        self.solve_raw(&mut x)?;
        let mut r = vec![0.0; self.n];
        self.residual(&x, b, &mut r);
        let mut berr = self.backward_error(&x, b, &r);
        let mut steps = 0;
        let mut dx = vec![0.0; self.n];
        while steps < max_refinement && berr.is_finite() && berr > tol {
            dx.copy_from_slice(&r);
            self.solve_raw(&mut dx)?;
            let x_old = x.clone();
            for (xi, di) in x.iter_mut().zip(&dx) {
                *xi += di;
            }
            self.residual(&x, b, &mut r);
            let new = self.backward_error(&x, b, &r);
            steps += 1;
            // stop if the error is not reduced by a factor of two (also for NaN)
            let converging = new < 0.5 * berr;
            let not_worse = new <= berr;
            if converging || not_worse {
                berr = new;
            } else {
                // diverged: keep the previous solution
                x = x_old;
                self.residual(&x, b, &mut r);
            }
            if !converging {
                break;
            }
        }
        Ok((
            x,
            SolveInfo {
                backward_error: berr,
                refinement_steps: steps,
            },
        ))
    }
}

fn parallelism(threads: usize) -> Par {
    #[cfg(not(target_family = "wasm"))]
    {
        if threads == 1 {
            Par::Seq
        } else {
            Par::rayon(threads) // 0: all threads of the global rayon pool
        }
    }
    #[cfg(target_family = "wasm")]
    {
        let _ = threads;
        Par::Seq
    }
}
