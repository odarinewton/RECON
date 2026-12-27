//! Optional RECON numerical kernels. Python remains the correctness reference.

/// Compute target minus source after validating dimensions and finite values.
pub fn difference(source: &[f64], target: &[f64]) -> Result<Vec<f64>, &'static str> {
    if source.len() != target.len() { return Err("vector dimensions must match"); }
    if source.iter().chain(target.iter()).any(|value| !value.is_finite()) {
        return Err("vectors must contain only finite values");
    }
    Ok(target.iter().zip(source.iter()).map(|(b, a)| b - a).collect())
}

#[cfg(test)]
mod tests {
    use super::difference;
    #[test]
    fn computes_target_minus_source() {
        assert_eq!(difference(&[1.0, 2.0], &[4.0, 8.0]).unwrap(), vec![3.0, 6.0]);
    }
    #[test]
    fn rejects_dimension_mismatch() { assert!(difference(&[1.0], &[1.0, 2.0]).is_err()); }
}
