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
use crate::static_lu::StaticLu;
use dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::ldlt::factor::LdltRegularization;
use faer::linalg::cholesky::llt::factor::LltRegularization;
use faer::perm::PermRef;
use faer::sparse::linalg::cholesky::{
    factorize_symbolic_cholesky, supernodal::SupernodalLdltRef, CholeskySymbolicParams,
    IntranodeLbltRef, LdltRef, LltRef, SymbolicCholesky, SymbolicCholeskyRaw, SymmetricOrdering,
};
use faer::sparse::linalg::lu::{
    factorize_symbolic_lu, LuRef, LuSymbolicParams, NumericLu, SymbolicLu,
};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::traits::ComplexField;
use faer::{Conj, MatMut, Par, Side};
use std::sync::Arc;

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
    /// `L U` with static pivoting on the structure of `A + A^T`, rows interchanged only
    /// inside the supernodes (non-symmetric, #38)
    StaticLu,
}

impl Kind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "llt" | "cholesky" => Ok(Kind::Llt),
            "ldlt" => Ok(Kind::Ldlt),
            "lblt" => Ok(Kind::Lblt),
            "lu" => Ok(Kind::Lu),
            "static_lu" => Ok(Kind::StaticLu),
            _ => Err(format!(
                "unknown factorization '{s}' (llt, ldlt, lblt, lu or static_lu)"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Llt => "llt",
            Kind::Ldlt => "ldlt",
            Kind::Lblt => "lblt",
            Kind::Lu => "lu",
            Kind::StaticLu => "static_lu",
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
    /// the symbolic Cholesky of the symmetric kinds, shared by both precisions (#42)
    chol: Option<Arc<SymbolicCholesky<usize>>>,
    lu_symbolic: Option<SymbolicLu<usize>>,
    lu_numeric: NumericLu<usize, T>,
    static_lu: Option<StaticLu<T>>,
    l_values: Vec<T>,
    subdiag: Vec<T>,
    perm_fwd: Vec<usize>,
    perm_inv: Vec<usize>,
    values: Vec<T>,
    rhs: Vec<T>,
    factorize_req: StackReq,
    solve_req: StackReq,
    factorized: bool,
    /// the number of perturbed pivots of the last LDLT decomposition
    perturbed: usize,
}

/// The number of pivots of an `L D L^T` decomposition that the static pivoting has
/// replaced by `+/- delta`, i.e. the entries of `D` with `|d| <= delta`: every pivot
/// with `|d| <= delta` is replaced by `+/- delta`. faer counts them only with given
/// signs of the pivots (`LdltRegularization::dynamic_regularization_signs`), hence they
/// are counted in the factor: `D` is on the diagonal of the dense block of every
/// supernode, or the first value of every column of a simplicial factor.
fn perturbed_pivots<T: Scalar>(
    symbolic: &SymbolicCholesky<usize>,
    l_values: &[T],
    delta: f64,
) -> usize {
    let small = |d: T| d.to_f64().abs() <= delta;
    match symbolic.raw() {
        SymbolicCholeskyRaw::Supernodal(this) => {
            let ldlt = SupernodalLdltRef::new(this, l_values);
            (0..this.n_supernodes())
                .map(|s| {
                    let block = ldlt.supernode(s).val();
                    (0..block.ncols()).filter(|&j| small(block[(j, j)])).count()
                })
                .sum()
        }
        SymbolicCholeskyRaw::Simplicial(this) => {
            let col_ptr = this.col_ptr();
            (0..this.nrows())
                .filter(|&j| small(l_values[col_ptr[j]]))
                .count()
        }
    }
}

fn buffer(req: StackReq) -> Result<MemBuffer, String> {
    MemBuffer::try_new(req).map_err(|_| "out of memory (workspace)".to_string())
}

/// The workspace of the numeric factorization and of the solve of LU for a parallelism.
fn lu_requirements<T: Scalar>(symbolic: &SymbolicLu<usize>, par: Par) -> (StackReq, StackReq) {
    (
        symbolic.factorize_numeric_lu_scratch::<T>(par, Default::default()),
        symbolic.solve_in_place_scratch::<T>(1, par),
    )
}

/// The workspace of the numeric factorization and of the solve of a symmetric kind for
/// a parallelism.
fn cholesky_requirements<T: Scalar>(
    kind: Kind,
    symbolic: &SymbolicCholesky<usize>,
    par: Par,
) -> (StackReq, StackReq) {
    let f = match kind {
        Kind::Llt => symbolic.factorize_numeric_llt_scratch::<T>(par, Default::default()),
        Kind::Ldlt => symbolic.factorize_numeric_ldlt_scratch::<T>(par, Default::default()),
        _ => symbolic.factorize_numeric_intranode_lblt_scratch::<T>(par, Default::default()),
    };
    (f, symbolic.solve_in_place_scratch::<T>(1, par))
}

impl<T: Scalar> Factor<T> {
    /// The fill-reducing ordering `perm[new] = old` of the symmetric kinds and of the
    /// static LU, None for LU (COLAMD, computed in the numeric factorization).
    fn ordering(&self) -> Option<Vec<usize>> {
        if let Some(lu) = &self.static_lu {
            return Some(lu.perm().to_vec());
        }
        let chol = self.chol.as_ref()?;
        Some(match chol.perm() {
            Some(p) => p.arrays().0.to_vec(),
            None => (0..chol.nrows()).collect(),
        })
    }

    fn analyze(
        kind: Kind,
        pattern: SymbolicSparseColMatRef<'_, usize>,
        ordering: &Ordering,
        par: Par,
    ) -> Result<Self, String> {
        let n = pattern.nrows();
        let mut static_lu = None;
        let (chol, lu_symbolic, factorize_req, solve_req) = match kind {
            Kind::StaticLu => {
                static_lu = Some(StaticLu::analyze(pattern, ordering)?);
                (None, None, StackReq::EMPTY, StackReq::EMPTY)
            }
            Kind::Lu => {
                let symbolic = factorize_symbolic_lu(pattern, LuSymbolicParams::default())
                    .map_err(|e| format!("symbolic LU failed: {e:?}"))?;
                let (f, s) = lu_requirements::<T>(&symbolic, par);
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
                let (f, s) = cholesky_requirements::<T>(kind, &symbolic, par);
                (Some(Arc::new(symbolic)), None, f, s)
            }
        };
        Ok(Self::from_analysis(
            kind,
            n,
            pattern.row_idx().len(),
            chol,
            lu_symbolic,
            static_lu,
            factorize_req,
            solve_req,
        ))
    }

    /// A factorization of an analysis, without values.
    #[allow(clippy::too_many_arguments)]
    fn from_analysis(
        kind: Kind,
        n: usize,
        nnz: usize,
        chol: Option<Arc<SymbolicCholesky<usize>>>,
        lu_symbolic: Option<SymbolicLu<usize>>,
        static_lu: Option<StaticLu<T>>,
        factorize_req: StackReq,
        solve_req: StackReq,
    ) -> Self {
        let len_val = chol.as_ref().map(|c| c.len_val()).unwrap_or(0);
        let k = if kind == Kind::Lblt { n } else { 0 };
        Self {
            kind,
            chol,
            lu_symbolic,
            lu_numeric: NumericLu::new(),
            static_lu,
            l_values: vec![T::from_f64(0.0); len_val],
            subdiag: vec![T::from_f64(0.0); k],
            perm_fwd: vec![0; k],
            perm_inv: vec![0; k],
            values: Vec::with_capacity(nnz),
            perturbed: 0,
            rhs: vec![T::from_f64(0.0); n],
            factorize_req,
            solve_req,
            factorized: false,
        }
    }

    /// The same analysis in the precision `U`, without a new symbolic factorization
    /// (#42). The symbolic Cholesky is shared, the symbolic LU and the structure of
    /// the static LU are copied.
    fn to_precision<U: Scalar>(&self, par: Par) -> Factor<U> {
        let (f, s) = match (&self.chol, &self.lu_symbolic) {
            (Some(chol), _) => cholesky_requirements::<U>(self.kind, chol, par),
            (None, Some(lu)) => lu_requirements::<U>(lu, par),
            (None, None) => (StackReq::EMPTY, StackReq::EMPTY),
        };
        Factor::from_analysis(
            self.kind,
            self.rhs.len(),
            self.values.capacity(),
            self.chol.clone(),
            self.lu_symbolic.clone(),
            self.static_lu.as_ref().map(|lu| lu.to_precision::<U>()),
            f,
            s,
        )
    }

    fn factorize(
        &mut self,
        pattern: SymbolicSparseColMatRef<'_, usize>,
        values: &[f64],
        perturbation: f64,
        par: Par,
    ) -> Result<(), String> {
        self.factorized = false;
        self.perturbed = 0;
        if let Some(lu) = self.static_lu.as_mut() {
            // static pivoting as for LDLT, relative to the largest value
            let amax = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let delta = T::from_f64(perturbation * amax).to_f64();
            lu.factorize(values, delta, par)?;
            self.perturbed = lu.perturbed;
            self.factorized = true;
            return Ok(());
        }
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
                // the pivots replaced by +/- eps, in the precision of the factor
                let delta = eps.to_f64();
                self.perturbed =
                    perturbed_pivots(self.chol.as_ref().unwrap(), &self.l_values, delta);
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
            Kind::StaticLu => unreachable!("factorized above"),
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

    /// The workspaces for another parallelism (the analysis stays).
    fn set_parallelism(&mut self, par: Par) {
        let (f, s) = match (&self.chol, &self.lu_symbolic) {
            (Some(chol), _) => cholesky_requirements::<T>(self.kind, chol, par),
            (None, Some(lu)) => lu_requirements::<T>(lu, par),
            (None, None) => (StackReq::EMPTY, StackReq::EMPTY),
        };
        self.factorize_req = f;
        self.solve_req = s;
    }

    /// Solve `A x = b` in place (`x` holds `b` on input), in the precision `T`.
    fn solve_in_place(&mut self, x: &mut [f64], par: Par) -> Result<(), String> {
        let n = x.len();
        for (r, &v) in self.rhs.iter_mut().zip(x.iter()) {
            *r = T::from_f64(v);
        }
        if let Some(lu) = self.static_lu.as_mut() {
            lu.solve_in_place(&mut self.rhs);
            for (v, r) in x.iter_mut().zip(self.rhs.iter()) {
                *v = r.to_f64();
            }
            return Ok(());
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
            Kind::StaticLu => unreachable!("solved above"),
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
    /// relative residual `|b - A x| / |b|` (max-norms; `|b - A x|` for `b = 0`)
    pub residual: f64,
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
    threads: usize,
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
            threads,
            perturbation: eps.sqrt(),
        })
    }

    /// The same analysis (ordering and symbolic factorization) in another precision,
    /// without a new analysis (#42). The values are not copied: `factorize()` is
    /// required.
    pub fn to_precision(&self, single_precision: bool) -> Self {
        let inner = match (&self.inner, single_precision) {
            (Inner::F64(f), false) => Inner::F64(f.to_precision::<f64>(self.par)),
            (Inner::F64(f), true) => Inner::F32(f.to_precision::<f32>(self.par)),
            (Inner::F32(f), false) => Inner::F64(f.to_precision::<f64>(self.par)),
            (Inner::F32(f), true) => Inner::F32(f.to_precision::<f32>(self.par)),
        };
        let eps = if single_precision {
            f32::EPSILON as f64
        } else {
            f64::EPSILON
        };
        Self {
            n: self.n,
            kind: self.kind,
            col_ptr: self.col_ptr.clone(),
            row_idx: self.row_idx.clone(),
            a_values: Vec::new(),
            a_norm_inf: 0.0,
            inner,
            par: self.par,
            threads: self.threads,
            perturbation: eps.sqrt(),
        }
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
    /// Set the threads of the numeric factorization and of the solve (1: sequential,
    /// 0: all threads of the global rayon pool; always sequential in WebAssembly). The
    /// analysis stays, only the workspaces are updated.
    pub fn set_threads(&mut self, threads: usize) {
        self.par = parallelism(threads);
        self.threads = threads;
        match &mut self.inner {
            Inner::F64(f) => f.set_parallelism(self.par),
            Inner::F32(f) => f.set_parallelism(self.par),
        }
    }

    /// The threads of the numeric factorization and of the solve (0: all).
    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn factor_nnz(&self) -> usize {
        match &self.inner {
            Inner::F64(f) => f
                .static_lu
                .as_ref()
                .map_or(f.l_values.len(), |lu| lu.len_val()),
            Inner::F32(f) => f
                .static_lu
                .as_ref()
                .map_or(f.l_values.len(), |lu| lu.len_val()),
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

    /// The fill-reducing ordering `perm[new] = old` of the analysis, which can be
    /// passed as `Ordering::Custom` to the analysis of another kind or precision of the
    /// same pattern. None for LU (COLAMD, computed in the numeric factorization).
    pub fn ordering(&self) -> Option<Vec<usize>> {
        match &self.inner {
            Inner::F64(f) => f.ordering(),
            Inner::F32(f) => f.ordering(),
        }
    }

    /// The number of perturbed pivots of the last factorization (static pivoting of
    /// the LDLT decomposition; 0 for the other kinds).
    pub fn perturbed_pivots(&self) -> usize {
        match &self.inner {
            Inner::F64(f) => f.perturbed,
            Inner::F32(f) => f.perturbed,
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
    /// double precision, until the backward error is below `tol`. If pivots were
    /// perturbed (static pivoting of the LDLT), the refinement also continues until the
    /// relative residual `|b - A x| / |b|` is below `tol`: the refinement recovers the
    /// solution of a nonsingular matrix, but not the part of `b` outside the range of a
    /// singular matrix. The refinement stops if its measure (the residual with perturbed
    /// pivots, else the backward error) is not reduced by a factor of two.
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
        let perturbed = self.perturbed_pivots() > 0;
        let inf = |v: &[f64]| v.iter().fold(0.0_f64, |m, a| m.max(a.abs()));
        let b_norm = inf(b);
        let relative = |r: &[f64]| {
            if b_norm > 0.0 {
                inf(r) / b_norm
            } else {
                inf(r)
            }
        };
        let done = |berr: f64, res: f64| berr <= tol && (!perturbed || res <= tol);
        let measure = |berr: f64, res: f64| if perturbed { res } else { berr };

        let mut x = b.to_vec();
        self.solve_raw(&mut x)?;
        let mut r = vec![0.0; self.n];
        self.residual(&x, b, &mut r);
        let mut berr = self.backward_error(&x, b, &r);
        let mut res = relative(&r);
        let mut steps = 0;
        let mut dx = vec![0.0; self.n];
        while steps < max_refinement && berr.is_finite() && !done(berr, res) {
            dx.copy_from_slice(&r);
            self.solve_raw(&mut dx)?;
            let x_old = x.clone();
            for (xi, di) in x.iter_mut().zip(&dx) {
                *xi += di;
            }
            self.residual(&x, b, &mut r);
            let (new_berr, new_res) = (self.backward_error(&x, b, &r), relative(&r));
            steps += 1;
            // stop if the measure is not reduced by a factor of two (also for NaN)
            let (old, new) = (measure(berr, res), measure(new_berr, new_res));
            let converging = new < 0.5 * old;
            // with perturbed pivots, only a converging step is kept: a step of a
            // singular matrix enlarges the solution along its null space
            let not_worse = !perturbed && new <= old;
            if converging || not_worse {
                berr = new_berr;
                res = new_res;
            } else {
                // diverged: keep the previous solution
                x = x_old;
                self.residual(&x, b, &mut r);
            }
            if !converging {
                break;
            }
        }
        let residual = if berr.is_finite() { res } else { f64::NAN };
        Ok((
            x,
            SolveInfo {
                backward_error: berr,
                refinement_steps: steps,
                residual,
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
