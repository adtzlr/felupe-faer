//! Sparsity patterns in the CSC format with sorted row indices: the positions of the
//! entries of a pattern in a superset pattern, and the union of two patterns. Both
//! are linear merges of the sorted row indices of every column. The indices are
//! `i64`, like the arrays of NumPy; `check()` validates the column pointers.

/// Check the column pointers of a pattern: they start at 0, do not decrease and end
/// at the number of row indices.
pub fn check(indptr: &[i64], nnz: usize) -> Result<(), String> {
    let valid = indptr.first() == Some(&0)
        && indptr.last() == Some(&(nnz as i64))
        && indptr.windows(2).all(|w| w[0] <= w[1]);
    if valid {
        Ok(())
    } else {
        Err("invalid column pointers of a pattern".into())
    }
}

/// The range of the row indices of column `j`.
fn column(indptr: &[i64], j: usize) -> std::ops::Range<usize> {
    indptr[j] as usize..indptr[j + 1] as usize
}

/// The positions of the entries of the pattern `(indptr, indices)` in the analyzed
/// pattern `(sup_indptr, sup_indices)`, or `None` if it is not a subset of it. Both
/// patterns have checked column pointers and sorted row indices in every column.
pub fn positions(
    indptr: &[i64],
    indices: &[i64],
    sup_indptr: &[i64],
    sup_indices: &[i64],
) -> Option<Vec<i64>> {
    if indptr.len() != sup_indptr.len() || indices.len() > sup_indices.len() {
        return None;
    }
    let mut out = Vec::with_capacity(indices.len());
    for j in 0..indptr.len().saturating_sub(1) {
        let sup = column(sup_indptr, j);
        let (mut k, end) = (sup.start, sup.end);
        for &row in &indices[column(indptr, j)] {
            while k < end && sup_indices[k] < row {
                k += 1;
            }
            if k == end || sup_indices[k] != row {
                return None;
            }
            out.push(k as i64);
            k += 1;
        }
    }
    Some(out)
}

/// The union of two patterns with the same number of columns, checked column pointers
/// and sorted row indices, as `(indptr, indices)` with sorted row indices.
pub fn union(
    a_indptr: &[i64],
    a_indices: &[i64],
    b_indptr: &[i64],
    b_indices: &[i64],
) -> (Vec<i64>, Vec<i64>) {
    let ncols = a_indptr.len().saturating_sub(1);
    let mut indptr = Vec::with_capacity(ncols + 1);
    let mut indices = Vec::with_capacity(a_indices.len().max(b_indices.len()));
    indptr.push(0);
    for j in 0..ncols {
        let a = &a_indices[column(a_indptr, j)];
        let b = &b_indices[column(b_indptr, j)];
        let (mut p, mut q) = (0, 0);
        while p < a.len() && q < b.len() {
            let (x, y) = (a[p], b[q]);
            if x <= y {
                p += 1;
            }
            if y <= x {
                q += 1;
            }
            indices.push(x.min(y));
        }
        indices.extend_from_slice(&a[p..]);
        indices.extend_from_slice(&b[q..]);
        indptr.push(indices.len() as i64);
    }
    (indptr, indices)
}

/// The transposition map of a pattern with checked column pointers and sorted row
/// indices: the values of the transposed matrix are `values[map[k]]` in the order of
/// the pattern, or `None` if the pattern is not symmetric. Then the arrays of a CSR
/// matrix are those of its CSC format, and only its values are reordered (#13).
pub fn transpose(indptr: &[i64], indices: &[i64]) -> Option<Vec<i64>> {
    let n = indptr.len().saturating_sub(1);
    // the next position in every column of the transposed matrix
    let mut next: Vec<usize> = indptr[..n].iter().map(|&p| p as usize).collect();
    let mut map = vec![0; indices.len()];
    for j in 0..n {
        for k in column(indptr, j) {
            // the entry (i, j) is the entry (j, i) of the transposed matrix; the columns
            // j run in increasing order, so the rows of every column i are sorted
            let i = usize::try_from(indices[k]).ok().filter(|&i| i < n)?;
            let p = next[i];
            if p >= indptr[i + 1] as usize || indices[p] != j as i64 {
                return None;
            }
            map[p] = k as i64;
            next[i] += 1;
        }
    }
    // every entry has a place and no column overflows, so all columns are full
    Some(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    // columns: [0, 2], [1], [0, 1, 2]
    const SUP_PTR: [i64; 4] = [0, 2, 3, 6];
    const SUP_IDX: [i64; 6] = [0, 2, 1, 0, 1, 2];

    #[test]
    fn subset() {
        let p = positions(&[0, 1, 2, 4], &[2, 1, 0, 2], &SUP_PTR, &SUP_IDX);
        assert_eq!(p, Some(vec![1, 2, 3, 5]));
        // the same pattern
        let p = positions(&SUP_PTR, &SUP_IDX, &SUP_PTR, &SUP_IDX);
        assert_eq!(p, Some((0..6).collect()));
    }

    #[test]
    fn not_a_subset() {
        // the entry (1, 0) is not in the analyzed pattern
        assert_eq!(positions(&[0, 1, 1, 1], &[1], &SUP_PTR, &SUP_IDX), None);
        // another number of columns
        assert_eq!(positions(&[0, 1], &[0], &SUP_PTR, &SUP_IDX), None);
    }

    #[test]
    fn union_of_patterns() {
        let (indptr, indices) = union(&SUP_PTR, &SUP_IDX, &[0, 1, 3, 3], &[1, 0, 2]);
        assert_eq!(indptr, vec![0, 3, 6, 9]);
        assert_eq!(indices, vec![0, 1, 2, 0, 1, 2, 0, 1, 2]);
        // a subset adds nothing
        let (indptr, indices) = union(&SUP_PTR, &SUP_IDX, &[0, 0, 1, 1], &[1]);
        assert_eq!(
            (indptr.as_slice(), indices.as_slice()),
            (&SUP_PTR[..], &SUP_IDX[..])
        );
    }

    #[test]
    fn transposition_map() {
        // the CSR arrays of [[1, 2, 0], [3, 4, 5], [0, 6, 7]] are the CSC arrays of its
        // transposed matrix, the map reorders the values to the CSC format
        let (indptr, indices) = ([0, 2, 5, 7], [0, 1, 0, 1, 2, 1, 2]);
        let map = transpose(&indptr, &indices).unwrap();
        let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let csc: Vec<f64> = map.iter().map(|&k| values[k as usize]).collect();
        assert_eq!(csc, vec![1.0, 3.0, 2.0, 4.0, 6.0, 5.0, 7.0]);
        // not symmetric: the entry (1, 2) has no entry (2, 1)
        assert_eq!(transpose(&SUP_PTR, &SUP_IDX), None);
        // a row index out of range
        assert_eq!(transpose(&[0, 1], &[1]), None);
    }

    #[test]
    fn checked_column_pointers() {
        assert!(check(&SUP_PTR, 6).is_ok());
        assert!(check(&SUP_PTR, 5).is_err());
        assert!(check(&[0, 2, 1, 6], 6).is_err());
        assert!(check(&[1, 6], 6).is_err());
    }
}
