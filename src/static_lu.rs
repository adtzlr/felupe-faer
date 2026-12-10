//! A supernodal `L U` decomposition with static pivoting on the structure of
//! `A + A^T` (#38), for non-symmetric matrices.
//!
//! The LU of faer pivots rows during the factorization, hence its symbolic structure is
//! that of `A^T A`. Like Pardiso (Li & Demmel 1998, Schenk & Gärtner 2004), this
//! decomposition keeps the structure of the symmetric analysis instead: the supernodes
//! of the symbolic Cholesky factorization of faer (on the pattern of `A + A^T`), with
//! `U` of the transposed structure of `L`. Rows are interchanged only inside the
//! diagonal block of a supernode (partial pivoting within the block), which keeps the
//! structure, e.g. for the zero diagonal of the pressure of a u-p-J. Pivots below
//! `delta` are perturbed to `+/- delta` (static pivoting); the iterative refinement of
//! the solver recovers the solution of the original matrix.
//!
//! The numeric factorization is right-looking: a factorized supernode updates the
//! supernodes of its rows, with the dense kernels of faer (matmul, triangular solves).
//!
//! Storage of a supernode `s` with the columns `b..e` (`nc = e - b`) and the
//! off-diagonal rows `R` (`nr = |R|`), both in the numbering of the ordering:
//!
//! * `L` panel, `(nc + nr) x nc`, column-major: the LU of the diagonal block (unit `L`
//!   below, `U` on and above the diagonal) and `L[R, b..e]` below it.
//! * `U^T` panel, `nr x nc`, column-major: `U[b..e, R]^T`.
//!
//! The row interchanges inside a diagonal block are applied to the panels of the
//! supernode, and deferred for the rows of `L` of its descendants: the forward
//! substitution permutes the accumulated values of a supernode before its solve.

use crate::ordering;
use crate::solver::{Ordering, Scalar};
use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_unit_lower_triangular_in_place,
};
use faer::perm::PermRef;
use faer::reborrow::*;
use faer::sparse::linalg::cholesky::{
    factorize_symbolic_cholesky, CholeskySymbolicParams, SymbolicCholeskyRaw, SymmetricOrdering,
};
use faer::sparse::linalg::SupernodalThreshold;
use faer::sparse::SymbolicSparseColMatRef;
use faer::{Accum, MatMut, MatRef, Par, Side};

/// The columns of the unblocked LU of a diagonal block.
const BLOCK: usize = 32;

/// The symbolic structure and the values of the decomposition.
pub struct StaticLu<T: Scalar> {
    n: usize,
    /// the fill-reducing ordering, `perm[new] = old`
    perm: Vec<usize>,
    /// the first column of each supernode (`ns + 1` values)
    begin: Vec<usize>,
    /// the off-diagonal rows of supernode `s`: `rows[row_ptr[s]..row_ptr[s + 1]]`
    row_ptr: Vec<usize>,
    rows: Vec<usize>,
    /// the offsets of the `L` panels and of the `U^T` panels in `values`
    l_ptr: Vec<usize>,
    u_ptr: Vec<usize>,
    /// the supernode of each column
    supernode: Vec<usize>,
    /// the position in `values` of each value of the matrix (its pattern)
    dest: Vec<usize>,
    values: Vec<T>,
    /// the row interchanges inside the diagonal blocks, relative to the block
    pivots: Vec<usize>,
    /// the number of perturbed pivots of the last factorization
    pub perturbed: usize,
    /// the workspace of the updates and of the solve
    work: Vec<T>,
    positions: Vec<usize>,
}

/// The full pattern of `A + A^T` with the diagonal, sorted (CSC).
fn symmetric_pattern(pattern: SymbolicSparseColMatRef<'_, usize>) -> (Vec<usize>, Vec<usize>) {
    let n = pattern.ncols();
    let mut columns: Vec<Vec<usize>> = (0..n).map(|j| vec![j]).collect();
    for j in 0..n {
        for &i in pattern.row_idx_of_col_raw(j) {
            columns[j].push(i);
            columns[i].push(j);
        }
    }
    let mut col_ptr = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::new();
    col_ptr.push(0);
    for column in columns.iter_mut() {
        column.sort_unstable();
        column.dedup();
        row_idx.extend_from_slice(column);
        col_ptr.push(row_idx.len());
    }
    (col_ptr, row_idx)
}

impl<T: Scalar> StaticLu<T> {
    /// The analysis of the pattern: ordering, supernodes and the positions of the values.
    pub fn analyze(
        pattern: SymbolicSparseColMatRef<'_, usize>,
        ordering: &Ordering,
    ) -> Result<Self, String> {
        let n = pattern.nrows();
        let (sym_ptr, sym_idx) = symmetric_pattern(pattern);
        let sym = SymbolicSparseColMatRef::new_checked(n, n, &sym_ptr, None, &sym_idx);

        let fwd: Vec<usize>;
        let inverse: Vec<usize>;
        let symmetric_ordering = match ordering {
            Ordering::Amd => SymmetricOrdering::Amd,
            Ordering::Natural => SymmetricOrdering::Identity,
            Ordering::Metis { pfactor } => {
                fwd = ordering::metis_nested_dissection(sym, *pfactor)?;
                inverse = ordering::invert_permutation(&fwd)?;
                SymmetricOrdering::Custom(PermRef::new_checked(&fwd, &inverse, n))
            }
            Ordering::Custom(p) => {
                if p.len() != n {
                    return Err("the ordering does not match the matrix".into());
                }
                fwd = p.clone();
                inverse = ordering::invert_permutation(&fwd)?;
                SymmetricOrdering::Custom(PermRef::new_checked(&fwd, &inverse, n))
            }
        };
        let symbolic = factorize_symbolic_cholesky(
            sym,
            Side::Lower,
            symmetric_ordering,
            CholeskySymbolicParams {
                supernodal_flop_ratio_threshold: SupernodalThreshold::FORCE_SUPERNODAL,
                ..Default::default()
            },
        )
        .map_err(|e| format!("symbolic Cholesky failed: {e:?}"))?;

        let (perm, perm_inv) = match symbolic.perm() {
            Some(p) => {
                let (f, i) = p.arrays();
                (f.to_vec(), i.to_vec())
            }
            None => ((0..n).collect(), (0..n).collect()),
        };
        let SymbolicCholeskyRaw::Supernodal(sn) = symbolic.raw() else {
            return Err("the symbolic factorization is not supernodal".into());
        };
        let ns = sn.n_supernodes();
        let mut begin: Vec<usize> = sn.supernode_begin().to_vec();
        begin.push(if ns > 0 {
            sn.supernode_end()[ns - 1]
        } else {
            0
        });
        let row_ptr = sn.col_ptr_for_row_idx().to_vec();
        let rows = sn.row_idx().to_vec();

        let mut supernode = vec![0; n];
        let mut l_ptr = Vec::with_capacity(ns + 1);
        let mut u_ptr = Vec::with_capacity(ns + 1);
        let (mut l_len, mut u_len, mut work) = (0, 0, 0);
        for s in 0..ns {
            let (nc, nr) = (begin[s + 1] - begin[s], row_ptr[s + 1] - row_ptr[s]);
            supernode[begin[s]..begin[s + 1]].fill(s);
            l_ptr.push(l_len);
            u_ptr.push(u_len);
            l_len += (nc + nr) * nc;
            u_len += nr * nc;
            work = work.max(nr * nr + nc);
        }
        l_ptr.push(l_len);
        u_ptr.push(u_len);
        for p in u_ptr.iter_mut() {
            *p += l_len;
        }

        // the position of each value of the matrix in the panels
        let mut dest = Vec::with_capacity(pattern.row_idx().len());
        for j in 0..n {
            for &i in pattern.row_idx_of_col_raw(j) {
                let (pi, pj) = (perm_inv[i], perm_inv[j]);
                // lower (and diagonal) values in the L panel of the column, upper values
                // in the diagonal block or in the U^T panel of the row
                let (s, row, col, lower) = if pi >= pj {
                    (supernode[pj], pi, pj, true)
                } else {
                    (supernode[pi], pj, pi, false)
                };
                let (b, e) = (begin[s], begin[s + 1]);
                let nc = e - b;
                let r = &rows[row_ptr[s]..row_ptr[s + 1]];
                let position = if row < e {
                    // the diagonal block (both triangles)
                    l_ptr[s] + (pj - b) * (nc + r.len()) + (pi - b)
                } else {
                    let q = r
                        .binary_search(&row)
                        .map_err(|_| "a value outside of the symbolic structure".to_string())?;
                    if lower {
                        l_ptr[s] + (col - b) * (nc + r.len()) + nc + q
                    } else {
                        u_ptr[s] + (col - b) * r.len() + q
                    }
                };
                dest.push(position);
            }
        }

        Ok(Self {
            n,
            perm,
            begin,
            row_ptr,
            rows,
            l_ptr,
            u_ptr,
            supernode,
            dest,
            values: vec![T::from_f64(0.0); u_len + l_len],
            pivots: vec![0; n],
            perturbed: 0,
            work: vec![T::from_f64(0.0); work.max(n)],
            positions: Vec::new(),
        })
    }

    /// The same structure in the precision `U`, without values (#42).
    pub fn to_precision<U: Scalar>(&self) -> StaticLu<U> {
        StaticLu {
            n: self.n,
            perm: self.perm.clone(),
            begin: self.begin.clone(),
            row_ptr: self.row_ptr.clone(),
            rows: self.rows.clone(),
            l_ptr: self.l_ptr.clone(),
            u_ptr: self.u_ptr.clone(),
            supernode: self.supernode.clone(),
            dest: self.dest.clone(),
            values: vec![U::from_f64(0.0); self.values.len()],
            pivots: vec![0; self.pivots.len()],
            perturbed: 0,
            work: vec![U::from_f64(0.0); self.work.len()],
            positions: Vec::new(),
        }
    }

    /// The fill-reducing ordering, `perm[new] = old`.
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// The number of stored values of `L` and `U` (with the zeros of the supernodes).
    pub fn len_val(&self) -> usize {
        self.values.len()
    }

    /// The numeric factorization of the values of the analyzed pattern. Pivots with
    /// `|d| <= delta` are perturbed to `+/- delta`.
    pub fn factorize(&mut self, values: &[f64], delta: f64, par: Par) -> Result<(), String> {
        if values.len() != self.dest.len() {
            return Err("the values do not match the pattern".into());
        }
        self.values.fill(T::from_f64(0.0));
        for (&p, &v) in self.dest.iter().zip(values) {
            self.values[p] += T::from_f64(v);
        }
        self.perturbed = 0;
        let delta = T::from_f64(delta);
        let ns = self.begin.len() - 1;
        for s in 0..ns {
            self.factorize_supernode(s, delta, par);
            self.update_ancestors(s, par);
        }
        Ok(())
    }

    /// The LU of the diagonal block of a supernode and the off-diagonal panels.
    fn factorize_supernode(&mut self, s: usize, delta: T, par: Par) {
        let (b, e) = (self.begin[s], self.begin[s + 1]);
        let nc = e - b;
        let nr = self.row_ptr[s + 1] - self.row_ptr[s];
        let (head, tail) = self.values.split_at_mut(self.u_ptr[s]);
        let l = &mut head[self.l_ptr[s]..self.l_ptr[s + 1]];
        let ut = &mut tail[..nr * nc];
        let mut l = MatMut::from_column_major_slice_mut(l, nc + nr, nc);
        let mut ut = MatMut::from_column_major_slice_mut(ut, nr, nc);
        let pivots = &mut self.pivots[b..e];

        let (mut diag, mut below) = l.rb_mut().split_at_row_mut(nc);
        self.perturbed += lu_in_place(diag.rb_mut(), pivots, delta, par);

        // the row interchanges of the block are the column interchanges of U^T
        for (c, &p) in pivots.iter().enumerate() {
            if p != c {
                for k in 0..nr {
                    let tmp = ut[(k, c)];
                    ut[(k, c)] = ut[(k, p)];
                    ut[(k, p)] = tmp;
                }
            }
        }
        if nr > 0 {
            // L[R, s] = A[R, s] U_ss^-1, i.e. U_ss^T L[R, s]^T = A[R, s]^T
            solve_lower_triangular_in_place(
                diag.rb().transpose(),
                below.rb_mut().transpose_mut(),
                par,
            );
            // U[s, R] = L_ss^-1 P A[s, R]
            solve_unit_lower_triangular_in_place(diag.rb(), ut.rb_mut().transpose_mut(), par);
        }
    }

    /// The updates of a factorized supernode to the supernodes of its rows.
    fn update_ancestors(&mut self, s: usize, par: Par) {
        let nc = self.begin[s + 1] - self.begin[s];
        let rows_s = &self.rows[self.row_ptr[s]..self.row_ptr[s + 1]];
        let nr = rows_s.len();
        let mut i0 = 0;
        while i0 < nr {
            let t = self.supernode[rows_s[i0]];
            let (bt, et) = (self.begin[t], self.begin[t + 1]);
            let nct = et - bt;
            let rows_t = &self.rows[self.row_ptr[t]..self.row_ptr[t + 1]];
            let nrt = rows_t.len();
            let i1 = i0 + rows_s[i0..].partition_point(|&r| r < et);
            let (m, k) = (nr - i0, i1 - i0);

            // the positions of the rows R_s[i0..] in the panel of t (a merge of the
            // sorted rows: the rows of s are a subset of those of t)
            self.positions.clear();
            let mut q = 0;
            for &r in &rows_s[i0..] {
                if r < et {
                    self.positions.push(r - bt);
                } else {
                    while rows_t[q] < r {
                        q += 1;
                    }
                    self.positions.push(nct + q);
                }
            }

            let (head, tail) = self.values.split_at_mut(self.l_ptr[t]);
            let ls = MatRef::from_column_major_slice(
                &head[self.l_ptr[s]..self.l_ptr[s + 1]],
                nc + nr,
                nc,
            );
            let (lt_and_rest, uts_and_rest) = tail.split_at_mut(self.u_ptr[s] - self.l_ptr[t]);
            let uts = MatRef::from_column_major_slice(&uts_and_rest[..nr * nc], nr, nc);
            let lt = &mut lt_and_rest[..self.l_ptr[t + 1] - self.l_ptr[t]];
            let ut_offset = self.u_ptr[t] - self.u_ptr[s];

            // L update: A[R_s[i0..], R_s[i0..i1]] -= L[R_s[i0..], s] U[s, R_s[i0..i1]]
            let mut work = MatMut::from_column_major_slice_mut(&mut self.work[..m * k], m, k);
            matmul(
                work.rb_mut(),
                Accum::Replace,
                ls.subrows(nc + i0, m),
                uts.subrows(i0, k).transpose(),
                T::from_f64(1.0),
                par,
            );
            let ld = nct + nrt;
            for c in 0..k {
                let col = (rows_s[i0 + c] - bt) * ld;
                for (r, &p) in self.positions.iter().enumerate() {
                    lt[col + p] -= work[(r, c)];
                }
            }

            // U update: A[R_s[i0..i1], R_s[i1..]] -= L[R_s[i0..i1], s] U[s, R_s[i1..]],
            // stored as U^T[R_s[i1..], R_s[i0..i1]]
            if i1 < nr {
                let m2 = nr - i1;
                let mut work = MatMut::from_column_major_slice_mut(&mut self.work[..m2 * k], m2, k);
                matmul(
                    work.rb_mut(),
                    Accum::Replace,
                    uts.subrows(i1, m2),
                    ls.subrows(nc + i0, k).transpose(),
                    T::from_f64(1.0),
                    par,
                );
                let ut = &mut uts_and_rest[ut_offset..ut_offset + nrt * nct];
                for c in 0..k {
                    let col = (rows_s[i0 + c] - bt) * nrt;
                    for (r, &p) in self.positions[k..].iter().enumerate() {
                        ut[col + p - nct] -= work[(r, c)];
                    }
                }
            }
            i0 = i1;
        }
    }

    /// Solve `A x = b` in place.
    pub fn solve_in_place(&mut self, x: &mut [T]) {
        let n = self.n;
        let ns = self.begin.len() - 1;
        let y = &mut self.work[..n];
        for (new, &old) in self.perm.iter().enumerate() {
            y[new] = x[old];
        }
        // forward substitution: P L
        for s in 0..ns {
            let (b, e) = (self.begin[s], self.begin[s + 1]);
            let nc = e - b;
            let rows = &self.rows[self.row_ptr[s]..self.row_ptr[s + 1]];
            let l = MatRef::from_column_major_slice(
                &self.values[self.l_ptr[s]..self.l_ptr[s + 1]],
                nc + rows.len(),
                nc,
            );
            for (c, &p) in self.pivots[b..e].iter().enumerate() {
                if p != c {
                    y.swap(b + c, b + p);
                }
            }
            for c in 0..nc {
                let yc = y[b + c];
                for r in c + 1..nc {
                    y[b + r] -= l[(r, c)] * yc;
                }
                for (k, &row) in rows.iter().enumerate() {
                    y[row] -= l[(nc + k, c)] * yc;
                }
            }
        }
        // backward substitution: U
        for s in (0..ns).rev() {
            let (b, e) = (self.begin[s], self.begin[s + 1]);
            let nc = e - b;
            let rows = &self.rows[self.row_ptr[s]..self.row_ptr[s + 1]];
            let l = MatRef::from_column_major_slice(
                &self.values[self.l_ptr[s]..self.l_ptr[s + 1]],
                nc + rows.len(),
                nc,
            );
            let ut = MatRef::from_column_major_slice(
                &self.values[self.u_ptr[s]..self.u_ptr[s + 1]],
                rows.len(),
                nc,
            );
            for c in 0..nc {
                let mut sum = y[b + c];
                for (k, &row) in rows.iter().enumerate() {
                    sum -= ut[(k, c)] * y[row];
                }
                y[b + c] = sum;
            }
            for c in (0..nc).rev() {
                let yc = y[b + c] / l[(c, c)];
                y[b + c] = yc;
                for r in 0..c {
                    y[b + r] -= l[(r, c)] * yc;
                }
            }
        }
        for (new, &old) in self.perm.iter().enumerate() {
            x[old] = y[new];
        }
    }
}

/// The LU of a square block with partial pivoting inside the block (recursive), in
/// place: unit `L` below the diagonal, `U` on and above it, `pivots[j]` the row
/// interchanged with row `j`. Pivots with `|d| <= delta` are perturbed to `+/- delta`.
/// Returns the number of perturbed pivots.
fn lu_in_place<T: Scalar>(mut a: MatMut<'_, T>, pivots: &mut [usize], delta: T, par: Par) -> usize {
    let (m, n) = (a.nrows(), a.ncols());
    if n <= BLOCK {
        let mut perturbed = 0;
        for j in 0..n {
            let mut p = j;
            let mut max = a[(j, j)].to_f64().abs();
            for i in j + 1..m {
                let v = a[(i, j)].to_f64().abs();
                if v > max {
                    max = v;
                    p = i;
                }
            }
            pivots[j] = p;
            if p != j {
                for c in 0..n {
                    let tmp = a[(j, c)];
                    a[(j, c)] = a[(p, c)];
                    a[(p, c)] = tmp;
                }
            }
            if max <= delta.to_f64() {
                let d = delta.to_f64();
                a[(j, j)] = T::from_f64(if a[(j, j)] < T::from_f64(0.0) { -d } else { d });
                perturbed += 1;
            }
            let d = a[(j, j)];
            for i in j + 1..m {
                a[(i, j)] /= d;
            }
            for c in j + 1..n {
                let ajc = a[(j, c)];
                if ajc != T::from_f64(0.0) {
                    for i in j + 1..m {
                        let lij = a[(i, j)];
                        a[(i, c)] -= lij * ajc;
                    }
                }
            }
        }
        return perturbed;
    }
    let n1 = n / 2;
    let (mut left, mut right) = a.rb_mut().split_at_col_mut(n1);
    let mut perturbed = lu_in_place(left.rb_mut(), &mut pivots[..n1], delta, par);
    apply_pivots(right.rb_mut(), &pivots[..n1], 0);
    {
        let (l11, l21) = left.rb().split_at_row(n1);
        let (mut a12, mut a22) = right.rb_mut().split_at_row_mut(n1);
        solve_unit_lower_triangular_in_place(l11.subcols(0, n1), a12.rb_mut(), par);
        matmul(
            a22.rb_mut(),
            Accum::Add,
            l21,
            a12.rb(),
            T::from_f64(-1.0),
            par,
        );
    }
    let a22 = right.rb_mut().subrows_mut(n1, m - n1);
    perturbed += lu_in_place(a22, &mut pivots[n1..], delta, par);
    apply_pivots(left.rb_mut().subrows_mut(n1, m - n1), &pivots[n1..], 0);
    for p in pivots[n1..].iter_mut() {
        *p += n1;
    }
    perturbed
}

/// Apply the row interchanges `pivots` (relative to `offset`) to `a`.
fn apply_pivots<T: Scalar>(mut a: MatMut<'_, T>, pivots: &[usize], offset: usize) {
    for (j, &p) in pivots.iter().enumerate() {
        let (j, p) = (j + offset, p + offset);
        if p != j {
            for c in 0..a.ncols() {
                let tmp = a[(j, c)];
                a[(j, c)] = a[(p, c)];
                a[(p, c)] = tmp;
            }
        }
    }
}
