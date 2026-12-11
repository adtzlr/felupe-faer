//! The symmetric diagonal scaling `D A D` of a sparse matrix in the CSC format with
//! `D_ii = 1 / sqrt(max_j |A_ij|)` (#35), in one pass with the reordering of the values
//! of a CSR matrix with a symmetric pattern (#13).

/// The values of a matrix in the CSC format `(indptr, indices)`, taken from
/// `values[map[k]]` (or `values[k]` without a map), scaled by `D A D` if `scale`.
/// Returns the values and the diagonal `D` (None without scaling). A row without
/// finite, nonzero values is not scaled (`D_ii = 1`), NaN-values are ignored. The
/// indices and the map are checked: the caller validates the column pointers with
/// `pattern::check()`.
pub fn values(
    indptr: &[i64],
    indices: &[i64],
    values: &[f64],
    map: Option<&[i64]>,
    scale: bool,
) -> Result<(Vec<f64>, Option<Vec<f64>>), String> {
    let n = indptr.len().saturating_sub(1);
    let nnz = indices.len();
    if !indices.iter().all(|&i| (i as u64) < n as u64) {
        return Err("a row index is out of range".into());
    }
    let mut out = match map {
        Some(map) if map.len() != nnz => return Err("the map does not match the pattern".into()),
        Some(map) if !map.iter().all(|&k| (k as u64) < values.len() as u64) => {
            return Err("an entry of the map is out of range".into())
        }
        Some(map) => map.iter().map(|&k| values[k as usize]).collect(),
        None if values.len() == nnz => values.to_vec(),
        None => return Err("the values do not match the pattern".into()),
    };
    if !scale {
        return Ok((out, None));
    }

    // the largest absolute value of every row (NaN is ignored)
    let mut rows = vec![0.0f64; n];
    for (&i, &v) in indices.iter().zip(&out) {
        let r = &mut rows[i as usize];
        *r = r.max(v.abs());
    }
    let d: Vec<f64> = rows
        .into_iter()
        .map(|r| {
            if r > 0.0 && r.is_finite() {
                1.0 / r.sqrt()
            } else {
                1.0
            }
        })
        .collect();

    for (j, &dj) in d.iter().enumerate() {
        let column = indptr[j] as usize..indptr[j + 1] as usize;
        for (v, &i) in out[column.clone()].iter_mut().zip(&indices[column]) {
            *v = *v * d[i as usize] * dj;
        }
    }
    Ok((out, Some(d)))
}

#[cfg(test)]
mod tests {
    use super::*;

    // [[4, 1], [1, 16]] and [[4, 0], [NaN, 0]] in the CSC format (NaN is ignored)
    const PTR: [i64; 3] = [0, 2, 4];
    const IDX: [i64; 4] = [0, 1, 0, 1];

    #[test]
    fn scaled() {
        let (v, d) = values(&PTR, &IDX, &[4.0, 1.0, 1.0, 16.0], None, true).unwrap();
        assert_eq!(d, Some(vec![0.5, 0.25]));
        assert_eq!(v, vec![1.0, 0.125, 0.125, 1.0]);
    }

    #[test]
    fn reordered() {
        // the CSR values of [[4, 2], [1, 16]] reordered to the CSC format
        let (v, d) = values(
            &PTR,
            &IDX,
            &[4.0, 2.0, 1.0, 16.0],
            Some(&[0, 2, 1, 3]),
            false,
        )
        .unwrap();
        assert_eq!((v, d), (vec![4.0, 1.0, 2.0, 16.0], None));
    }

    #[test]
    fn rows_without_scale() {
        let (_, d) = values(&PTR, &IDX, &[4.0, f64::NAN, 0.0, 0.0], None, true).unwrap();
        assert_eq!(d, Some(vec![0.5, 1.0]));
    }

    #[test]
    fn checked() {
        assert!(values(&PTR, &IDX, &[1.0; 3], None, true).is_err());
        assert!(values(&PTR, &IDX, &[1.0; 4], Some(&[0, 1, 2, 4]), true).is_err());
        assert!(values(&PTR, &[0, 2, 0, 1], &[1.0; 4], None, true).is_err());
    }
}
