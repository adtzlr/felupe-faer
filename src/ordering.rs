//! Fill-reducing orderings.

use faer::sparse::SymbolicSparseColMatRef;

/// Return the inverse of a permutation, or an error if it is not a permutation.
pub fn invert_permutation(fwd: &[usize]) -> Result<Vec<usize>, String> {
    let n = fwd.len();
    let mut inv = vec![usize::MAX; n];
    for (new, &old) in fwd.iter().enumerate() {
        if old >= n || inv[old] != usize::MAX {
            return Err("the ordering is not a permutation".into());
        }
        inv[old] = new;
    }
    Ok(inv)
}

/// The adjacency (METIS graph, CSR) of the symmetrized pattern `A + A^T` without
/// the diagonal.
fn adjacency(pattern: SymbolicSparseColMatRef<'_, usize>) -> (Vec<i32>, Vec<i32>) {
    let n = pattern.nrows();
    let col_ptr = pattern.col_ptr();
    let row_idx = pattern.row_idx();
    // count both (i, j) and (j, i), then remove duplicates per vertex
    let mut degree = vec![0usize; n];
    for j in 0..n {
        for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            if i != j {
                degree[i] += 1;
                degree[j] += 1;
            }
        }
    }
    let mut start = vec![0usize; n + 1];
    for v in 0..n {
        start[v + 1] = start[v] + degree[v];
    }
    let mut fill = start.clone();
    let mut neighbours = vec![0usize; start[n]];
    for j in 0..n {
        for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            if i != j {
                neighbours[fill[i]] = j;
                fill[i] += 1;
                neighbours[fill[j]] = i;
                fill[j] += 1;
            }
        }
    }
    let mut xadj = Vec::with_capacity(n + 1);
    let mut adjncy = Vec::with_capacity(start[n] / 2 + 1);
    let mut mark = vec![usize::MAX; n];
    xadj.push(0i32);
    for v in 0..n {
        for &w in &neighbours[start[v]..start[v + 1]] {
            if mark[w] != v {
                mark[w] = v;
                adjncy.push(w as i32);
            }
        }
        xadj.push(adjncy.len() as i32);
    }
    (xadj, adjncy)
}

/// Nested dissection ordering (`perm[new] = old`) by METIS of the symmetrized pattern.
pub fn metis_nested_dissection(
    pattern: SymbolicSparseColMatRef<'_, usize>,
    pfactor: i32,
) -> Result<Vec<usize>, String> {
    use metis_sys as m;
    let n = pattern.nrows();
    if n == 0 {
        return Ok(Vec::new());
    }
    let (mut xadj, mut adjncy) = adjacency(pattern);
    if adjncy.is_empty() {
        // no off-diagonal entries (e.g. a diagonal matrix): any ordering is optimal
        return Ok((0..n).collect());
    }
    let mut nvtxs = n as m::idx_t;
    let mut options = [0 as m::idx_t; m::METIS_NOPTIONS as usize];
    let mut perm = vec![0 as m::idx_t; n];
    let mut iperm = vec![0 as m::idx_t; n];
    let status = unsafe {
        m::METIS_SetDefaultOptions(options.as_mut_ptr());
        options[m::moptions_et_METIS_OPTION_PFACTOR as usize] = pfactor;
        // deterministic orderings
        options[m::moptions_et_METIS_OPTION_SEED as usize] = 42;
        m::METIS_NodeND(
            &mut nvtxs,
            xadj.as_mut_ptr(),
            adjncy.as_mut_ptr(),
            std::ptr::null_mut(),
            options.as_mut_ptr(),
            perm.as_mut_ptr(),
            iperm.as_mut_ptr(),
        )
    };
    if status != m::rstatus_et_METIS_OK {
        return Err(format!("METIS_NodeND failed with status {status}"));
    }
    // METIS: row i of the permuted matrix is row perm[i] of the original (new -> old)
    Ok(perm.into_iter().map(|p| p as usize).collect())
}
